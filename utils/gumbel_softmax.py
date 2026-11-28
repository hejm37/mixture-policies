import torch
import torch.nn.functional as F
from torch.distributions import MixtureSameFamily, Categorical
from torch.distributions.utils import probs_to_logits


# below implementation of gumbel softmax is taken from
# https://gist.github.com/yzh119/fd2146d2aeb329d067568a493b20172f
def sample_gumbel(shape, eps=1e-20):
    U = torch.rand(shape)
    return -torch.log(-torch.log(U + eps) + eps)


def gumbel_softmax_sample(logits, temperature, eps):
    y = logits + sample_gumbel(logits.size(), eps).to(logits.device)
    return F.softmax(y / temperature, dim=-1)


def gumbel_softmax(logits, temperature, eps):
    """
    ST-gumbel-softmax
    input: [*, n_class]
    return: flatten --> [*, n_class] an one-hot vector
    """
    y = gumbel_softmax_sample(logits, temperature, eps)
    
    shape = y.size()
    _, ind = y.max(dim=-1)
    y_hard = torch.zeros_like(y).view(-1, shape[-1])
    y_hard.scatter_(1, ind.view(-1, 1), 1)
    y_hard = y_hard.view(*shape)
    # Set gradients w.r.t. y_hard gradients w.r.t. y
    return  (y_hard - y).detach() + y


class GumbelSoftmaxCategorical(Categorical):

    def __init__(self, probs=None, logits=None, temperature=0.1,
                 validate_args=None, eps=1e-20):
        super().__init__(probs=probs, logits=logits, validate_args=validate_args)
        if self.logits is None:
            self.logits = probs_to_logits(probs)
        self.temperature = temperature
        self.eps = eps

    def rsample(self, sample_shape=torch.Size()):
        if not isinstance(sample_shape, torch.Size):
            sample_shape = torch.Size(sample_shape)
        logits_2d = self.logits.reshape(-1, self._num_events)
        samples_2d = gumbel_softmax(logits_2d, self.temperature, self.eps)
        result_shape = sample_shape + self._batch_shape + self._event_shape + torch.Size([-1])
        return samples_2d.reshape(result_shape)


class MixtureModel(MixtureSameFamily):

    def mix_sample(self, sample_shape=torch.Size()):
        with torch.no_grad():
            sample_len = len(sample_shape)
            batch_len = len(self.batch_shape)
            gather_dim = sample_len + batch_len
            es = self.event_shape

            # mixture samples [n, B]
            mix_sample = self.mixture_distribution.sample(sample_shape)
            mix_shape = mix_sample.shape

        # component samples [n, B, k, E]
        comp_samples = self.component_distribution.rsample(sample_shape)

        # Gather along the k dimension
        mix_sample_r = mix_sample.reshape(
            mix_shape + torch.Size([1] * (len(es) + 1)))
        mix_sample_r = mix_sample_r.repeat(
            torch.Size([1] * len(mix_shape)) + torch.Size([1]) + es)

        samples = torch.gather(comp_samples, gather_dim, mix_sample_r)
        return samples.squeeze(gather_dim), mix_sample

    def rsample(self, sample_shape=torch.Size()):
        sample_len = len(sample_shape)
        batch_len = len(self.batch_shape)
        gather_dim = sample_len + batch_len

        # mixture samples [n, B, k] -> [n, B, k, 1], broadcast over the event dim
        mix_sample = self.mixture_distribution.rsample(sample_shape).unsqueeze(-1)

        # component samples [n, B, k, E]
        comp_samples = self.component_distribution.rsample(sample_shape)

        # Mix along the k dimension
        samples = torch.mul(comp_samples, mix_sample).sum(dim=gather_dim)
        return samples
