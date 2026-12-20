import torch.nn as nn 



class Encoder(nn.Module) : 
    def __init__(self) : 
        super().__init__()
        # CIFAR100 images is in form rgb => in_channels = 3 
        first_layer_args = dict(
            in_channels = 3 , # CIFAR100 images is in form rgb => in_channels = 3 
            out_channels = 16 , # design choice 
            kernel_size = 3 , # design choice 
            stride = 2 ,
            padding = 1 ,
            dilation = 1 
        )
        # H1 = floor([H_in + 2*P - D*(K-1) - 1 ] / s ) + 1 
        # for image first layer H_in = 32 => H1 = floor([32 + 2 - 1*(3-1) - 1] / 2 + 1 ) = 16 
        second_layer_args = dict(
            in_channels = 16 , 
            out_channels = 32 , # design choice 
            kernel_size = 3 , # design choice 
            stride = 2 ,
            padding = 1 ,
            dilation = 1 
        )
        third_layer_args = dict(
            in_channels = 32 ,
            out_channels = 64 , # design choice 
            kernel_size = 3 , # design choice 
            stride = 2 ,
            padding = 1 ,
            dilation = 1 
        )
        self.layers = nn.Sequential(
            nn.Conv2d(**first_layer_args) , nn.ReLU() , # => 32 -> 16 
            nn.Conv2d(**second_layer_args) , nn.ReLU() , # => 16 -> 8 
            nn.Conv2d(**third_layer_args) , nn.ReLU() , # => 8 -> 4 

        )

    def forward(self,x) : 
        y = self.layers(x)
        return y 

class Decoder(nn.Module) : 
    def __init__(self) : 
        super().__init__()
        # ConvTranspose2d output height formula:
        # H_out = (H_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + output_padding + 1
        first_layer_args  = dict(
            in_channels = 64 , # => output the encode channels 
            out_channels = 32 ,  # reverse order of channels decreasing 
            kernel_size=3,
            stride=2,
            padding=1 , output_padding=1

        ) # => 4x4 => 8x8
        second_layer_args  = dict(
            in_channels = 32 , # => output the encode channels 
            out_channels = 16 ,  # reverse order of channels decreasing 
            kernel_size=3,
            stride=2,
            padding=1, output_padding=1
        ) # => 8x8 => 16x16
        third_layer_args = dict(
            in_channels = 16 , # => output the encode channels 
            out_channels = 3 ,  # reverse order of channels decreasing 
            kernel_size=3,
            stride=2,
            padding=1, output_padding=1
        ) # => 16x16 => 32x32

        self.layers = nn.Sequential(
            nn.ConvTranspose2d(**first_layer_args) , nn.ReLU() , # => 32 -> 16 
            nn.ConvTranspose2d(**second_layer_args) , nn.ReLU() , # => 16 -> 8 
            nn.ConvTranspose2d(**third_layer_args) , nn.Sigmoid() , # => 8 -> 4 
        )

    def forward(self,x) : 
        y = self.layers(x)
        return y 


class AutoEncoder(nn.Module) : 
    def __init__(self) : 
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self,x) :
        y = self.encoder(x)
        z = self.decoder(y)
        return z 


