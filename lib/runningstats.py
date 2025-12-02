import sys
import torch


class Stats:

    def __init__(self, dim=0, keepdim=True, eps=1e-9):
        if type(dim) == int:
            dim = (dim,)
        self.dim = dim
        self.keepdim = keepdim
        self.eps = eps
        self.reset()

    def reset(self):
        self.count = 0
        self.batchcount = 0
        self._mean = None
        self._c2 = None

    def _return(self, x):
        if not self.keepdim:
            x = x.squeeze(self.dim)
        return x

    def _get_batchcount(self, x):
        n = 1
        for dim in self.dim:
            n *= x.size(dim)
        return n

    def add(self, x):
        batch_count = self._get_batchcount(x)
        batch_mean = x.mean(self.dim, keepdim=True)
        centered = x - batch_mean
        self.batchcount += 1
        if self._mean is None:
            self.count = batch_count
            self._mean = batch_mean
            self._c2 = centered.pow(2).sum(self.dim, keepdim=True)
        else:
            oldcount = self.count
            self.count += batch_count
            newfrac = batch_count / self.count
            delta = (batch_mean - self._mean) * newfrac
            self._mean += delta
            self._c2 += centered.pow(2).sum(self.dim, keepdim=True)
            self._c2 += delta.pow(2) * newfrac * oldcount

    def mean(self):
        return self._return(self._mean)

    def var(self):
        return self._return(self._c2 / (self.count - 1))

    def std(self):
        return self.var().sqrt()

    def zscore(self, x):
        mu = self.mean()
        sigma = self.std()
        return (x - mu) / (sigma + self.eps)
