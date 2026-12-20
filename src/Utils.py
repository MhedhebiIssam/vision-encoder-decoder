

import math

def conv2d_output_size(h_in, kernel_size, stride=1, padding=0, dilation=1):
    """
    Compute the output height of a Conv2d layer.
    """
    h_out = math.floor(
        (h_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1
    )
    return h_out

def conv_transpose2d_output_size(
    h_in,
    kernel_size,
    stride=1,
    padding=0,
    dilation=1,
    output_padding=0
):
    return (
        (h_in - 1) * stride
        - 2 * padding
        + dilation * (kernel_size - 1)
        + output_padding
        + 1
    )


# # Example: 4 -> 8
# h_out = conv_transpose2d_output_size(
#     h_in=8,
#     kernel_size=3,
#     stride=2,
#     padding=1,
#     dilation=1,
#     output_padding=1
# )

# print(h_out)  # 8

# # Example
# h_in = 32

# h_out = conv2d_output_size(
#     h_in=h_in,
#     kernel_size=4,
#     stride=2,
#     padding=1
# )

# print(h_out)  # 16