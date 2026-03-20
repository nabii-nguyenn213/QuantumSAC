#######################################################################
# Copyright (C) 2017 Shangtong Zhang(zhangshangtong.cpp@gmail.com)    #
# Permission given to modify the code as long as you keep this        #
# declaration at the top                                              #
#######################################################################
import numpy as np

class BaseNormalizer:
    def __init__(self, read_only=False):
        self.read_only = read_only

    def set_read_only(self):
        self.read_only = True

    def unset_read_only(self):
        self.read_only = False

    def state_dict(self):
        return None

    def load_state_dict(self, _):
        return


class RunningMeanStd:
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        self.mean, self.var, self.count = update_mean_var_count_from_moments(
            self.mean, self.var, self.count, batch_mean, batch_var, batch_count
        )


def update_mean_var_count_from_moments(mean, var, count, batch_mean, batch_var, batch_count):
    delta = batch_mean - mean
    tot_count = count + batch_count
    new_mean = mean + delta * batch_count / tot_count
    m_a = var * count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + np.square(delta) * count * batch_count / tot_count
    new_var = m2 / tot_count
    new_count = tot_count
    return new_mean, new_var, new_count


class MeanStdNormalizer(BaseNormalizer):
    def __init__(self, read_only=False, clip=10.0, epsilon=1e-8):
        super().__init__(read_only=read_only)
        self.rms = None
        self.clip = clip
        self.epsilon = epsilon

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]

        if self.rms is None:
            self.rms = RunningMeanStd(shape=x.shape[1:])

        if not self.read_only:
            self.rms.update(x)

        out = (x - self.rms.mean) / np.sqrt(self.rms.var + self.epsilon)
        return np.clip(out, -self.clip, self.clip)

    def state_dict(self):
        if self.rms is None:
            return None
        return {
            "mean": self.rms.mean.copy(),
            "var": self.rms.var.copy(),
            "count": float(self.rms.count),
            "clip": float(self.clip),
            "epsilon": float(self.epsilon),
        }

    def load_state_dict(self, saved):
        if saved is None:
            self.rms = None
            return

        mean = np.asarray(saved["mean"], dtype=np.float64)
        var = np.asarray(saved["var"], dtype=np.float64)
        count = float(saved.get("count", 1e-4))

        self.rms = RunningMeanStd(shape=mean.shape)
        self.rms.mean = mean
        self.rms.var = var
        self.rms.count = count

        self.clip = float(saved.get("clip", self.clip))
        self.epsilon = float(saved.get("epsilon", self.epsilon))
