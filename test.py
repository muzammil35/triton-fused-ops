import torch

x = torch.arange(24).reshape(4, 6)
#print(torch.randn(3, 5).stride()) #(5,1)
#print(torch.randn(2, 3, 4).stride()) #(12, 4, 1)
#y = x[1:3]
#print(y.stride()) #(6,1)
#print(y.is_contiguous()) #True
#y = x[:, 1:4]
#print(y.stride()) #(6,1)
#print(y.is_contiguous())

#y = x[::2]
#print(y.shape)
#print(y.stride()) #(12, 1)
#print(y.is_contiguous()) #False





