import torch.nn as nn
import torch
import pandas as pd


class X_Normalize_Z_Score_base(nn.Module):
    def __init__(self):
        super(X_Normalize_Z_Score_base, self).__init__()
        
    def normalize(self, x):
        self.mean = self.mean.to(x.device)
        self.std = self.std.to(x.device)
        return (x - self.mean) / self.std
    
    def denormalize(self, x):
        self.mean = self.mean.to(x.device)
        self.std = self.std.to(x.device)
        return x * self.std + self.mean

class Y_Normalize_Z_Score_base(nn.Module):
    def __init__(self):
        super(Y_Normalize_Z_Score_base, self).__init__()
        
    def normalize(self, x):
        B, T = x.shape
        mean = self.mean.to(x.device)[:B, :T]
        std = self.std.to(x.device)[:B, :T]
        return (x - mean) / std
    
    def denormalize(self, x):
        B, T = x.shape
        mean = self.mean.to(x.device)[:B, :T]
        std = self.std.to(x.device)[:B, :T]
        return x * std + mean
    
class X_surface_Normalize_Z_Score(X_Normalize_Z_Score_base):
    def __init__(self):
        super().__init__()
        # u10, v10, t2m, slp, sstfillwithzero, elevationmaxminstd(has been normalized with maxminscaler, 6000 for positive, -9500 for negative)), landseamask(range from 0 to 100, and be normalized with 0 mean and 100 std)
        # X_surface shape is (b, variable, time, lat, lon)
        mean = torch.tensor([-1.184565631, 0.956482401, 299.6708996, 100727.901, 256.698567, 0, 0]).reshape(1, -1, 1, 1, 1)
        std = torch.tensor([6.14379438, 6.188082191, 2.747160757, 538.3048882, 106.799465, 1, 100]).reshape(1, -1, 1, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        
class X_isobar_Normalize_Z_Score(X_Normalize_Z_Score_base):
    def __init__(self):
        super().__init__()
        # [u, v, tmp, rh, gph]
        # [100, 200, 300, 500, 700, 850, 950]
        # X_isobar shape is (B, variable, input_time, level, lat, lon)
        mean = torch.tensor([-6.134919454, 0.813562023, 0.867445404, 0.789262116, 0.425470399, -0.472262775, -1.403129985, -1.713371544, 1.412167708, 2.185431504, 2.6306693, 2.732174561, 2.24320928, 1.623936132, 194.4201095, 222.3713724, 244.2175138, 268.8573368, 283.4292143, 291.34231, 295.922844, 77.38039132, 70.01214093, 56.49123403, 55.03224389, 64.37909487, 77.35684915, 87.89124652, 163173.2438, 122212.3409, 95049.94792, 57338.90785, 30605.24538, 14493.5401, 5042.87599])
        std = torch.tensor([11.78194853, 12.87838661, 10.43329765, 8.816059434, 8.788907831, 9.243568033, 8.697807573, 7.04592158, 9.542073851, 8.020013622, 8.010942413, 7.953981043, 8.460935719, 8.687641518, 4.782135141, 1.927890087, 2.027949179, 1.808594183, 1.813793221, 2.265521709, 2.56456017, 30.93965318, 32.00747717, 32.85010027, 29.67132475, 21.38420733, 14.36958253, 9.421776743, 643.7014919, 578.4951342, 505.4236154, 424.8297612, 412.3957213, 425.9431322, 448.2122478])
        mean = mean.reshape(1, 5, 1, 7, 1, 1)
        std = std.reshape(1, 5, 1, 7, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)    
        
class X_1d_Normalize_Z_Score(X_Normalize_Z_Score_base):
    def __init__(self):
        super().__init__()
        # [B, T, variable]
        mean = torch.tensor([31.376464790274888]).reshape(1, 1, -1)
        std = torch.tensor([11.651579826164326]).reshape(1, 1, -1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

class Y_Normalize_Z_Score(Y_Normalize_Z_Score_base):
    def __init__(self):
        super().__init__()
        mean = torch.tensor([0.106387868, 0.305647841, 0.571783281, 0.87747009, 1.188557214, 1.496012039, 1.797527911, 2.068918805, 2.307380373, 2.511431316, 2.667179961, 2.78579283, 2.860146468, 2.878352612, 2.882627177, 2.842471844, 2.745186136, 2.613240418, 2.458404396, 2.274136862])
        std = torch.tensor([3.097850536, 5.270051936, 7.194156878, 8.884880197, 10.40370867, 11.74859641, 12.92539914, 13.93601468, 14.79107612, 15.50532473, 16.12965572, 16.66139295, 17.08085306, 17.40665998, 17.6503338, 17.85062645, 17.99443358, 18.07467762, 18.13601214, 18.18957264])
        mean = mean.reshape(1, -1)
        std = std.reshape(1, -1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)