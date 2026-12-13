import torch
import torch.nn as nn
import torch.ao.nn.quantized.functional as F_q
from Networks.yolo_head import ANCHORS, decode_yolo


class QConv2dLeakyReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, padding, use_relu=True):
        super().__init__()
        # placeholder weights, replaced by transfer_to_quantized_model or a loaded state dict
        qweight = torch.quantize_per_tensor(torch.randn(out_ch, in_ch, kernel_size, kernel_size), 
                                            scale=0.01, zero_point=0, dtype=torch.qint8)
        self.weight = nn.Parameter(qweight, requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_ch), requires_grad=False)
        
        # separate quantization parameters for the conv output and the LeakyReLU output
        self.register_buffer('conv_scale', torch.tensor(0.1))
        self.register_buffer('conv_zp', torch.tensor(0))
        self.register_buffer('relu_scale', torch.tensor(0.1))
        self.register_buffer('relu_zp', torch.tensor(0))
        
        self.stride, self.padding, self.use_relu = stride, padding, use_relu
        self.repack_weights()

    def repack_weights(self):
        self._prepack = torch.ops.quantized.conv2d_prepack(
            self.weight, 
            self.bias, 
            [self.stride, self.stride], 
            [self.padding, self.padding], # Padding (Pos 4)
            [1, 1],                       # Dilation (Pos 5)
            1                             # Groups
        )

    def forward(self, x):
        # 1. conv, requantized with the conv output scale
        x = torch.ops.quantized.conv2d(x, self._prepack, self.conv_scale, self.conv_zp)
        # 2. LeakyReLU with its own output scale
        if self.use_relu:
            return F_q.leaky_relu(x, negative_slope=0.1, scale=float(self.relu_scale), zero_point=int(self.relu_zp))
        return x


class QTinyYoloV2(nn.Module):
    def __init__(self, channels, num_classes=1):
        super().__init__()
        self.register_buffer("in_scale", torch.tensor(0.1))
        self.register_buffer("in_zp", torch.tensor(0))

        self.pad = nn.ReflectionPad2d((0, 1, 0, 1))

        self.register_buffer('anchors', torch.tensor(ANCHORS))
        
        #channels from densify_yolo_state_dict
        self.qconv1 = QConv2dLeakyReLU(3,           channels[0], 3, 1, 1,)
        self.qconv2 = QConv2dLeakyReLU(channels[0], channels[1], 3, 1, 1)
        self.qconv3 = QConv2dLeakyReLU(channels[1], channels[2], 3, 1, 1)
        self.qconv4 = QConv2dLeakyReLU(channels[2], channels[3], 3, 1, 1)
        self.qconv5 = QConv2dLeakyReLU(channels[3], channels[4], 3, 1, 1)
        self.qconv6 = QConv2dLeakyReLU(channels[4], channels[5], 3, 1, 1)
        self.qconv7 = QConv2dLeakyReLU(channels[5], channels[6], 3, 1, 1)
        self.qconv8 = QConv2dLeakyReLU(channels[6], channels[7], 3, 1, 1)
        
        self.qconv9 = QConv2dLeakyReLU(channels[7], 5 * (5 + num_classes), 1, 1, 0, use_relu=False)


    def repack_all(self):
        for i in range(1, 10):
            getattr(self, f"qconv{i}").repack_weights()

    def forward(self, x, yolo=True):
        x = torch.quantize_per_tensor(x, self.in_scale, self.in_zp, torch.quint8)

        x = nn.quantized.functional.max_pool2d(self.qconv1(x), 2, 2)
        x = nn.quantized.functional.max_pool2d(self.qconv2(x), 2, 2)
        x = nn.quantized.functional.max_pool2d(self.qconv3(x), 2, 2)
        x = nn.quantized.functional.max_pool2d(self.qconv4(x), 2, 2)
        x = nn.quantized.functional.max_pool2d(self.qconv5(x), 2, 2)

        x = self.qconv6(x)
        x = torch.nn.functional.pad(x, (0, 1, 0, 1), mode='constant', value=int(self.qconv6.relu_zp))
        x = nn.quantized.functional.max_pool2d(x, 2, 1)

        x = self.qconv7(x)
        x = self.qconv8(x)

        x = self.qconv9(x)

        # INT8 -> Float 
        x = torch.dequantize(x)

        if yolo:
            x = decode_yolo(x, self.anchors)

        return x