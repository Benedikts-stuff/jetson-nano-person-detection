"""YOLOv2 output decoding shared by the fused, pruned and quantized TinyYOLOv2 variants.

The anchors and the decoding follow the TinyYOLOv2 reference model provided by the
course (Networks/tinyyolov2_default.py).
"""
import torch

ANCHORS = ((1.08, 1.19),
           (3.42, 4.41),
           (6.63, 11.38),
           (9.42, 5.11),
           (16.62, 10.52),)


def decode_yolo(x, anchors):
    """Turn raw head output (B, A*(5+C), H, W) into (B, A, H, W, 5+C) boxes.

    Box centres and sizes are relative to the image (0..1), followed by the
    objectness score and the class probabilities.
    """
    nB, _, nH, nW = x.shape

    x = x.view(nB, anchors.shape[0], -1, nH, nW).permute(0, 1, 3, 4, 2)

    anchors = anchors.to(dtype=x.dtype, device=x.device)
    range_y, range_x, = torch.meshgrid(
        torch.arange(nH, dtype=x.dtype, device=x.device),
        torch.arange(nW, dtype=x.dtype, device=x.device),
        indexing="ij"
    )
    anchor_x, anchor_y = anchors[:, 0], anchors[:, 1]

    return torch.cat([
        (x[:, :, :, :, 0:1].sigmoid() + range_x[None, None, :, :, None]) / nW,  # x center
        (x[:, :, :, :, 1:2].sigmoid() + range_y[None, None, :, :, None]) / nH,  # y center
        (x[:, :, :, :, 2:3].exp() * anchor_x[None, :, None, None, None]) / nW,  # Width
        (x[:, :, :, :, 3:4].exp() * anchor_y[None, :, None, None, None]) / nH,  # Height
        x[:, :, :, :, 4:5].sigmoid(),  # confidence
        x[:, :, :, :, 5:].softmax(-1), ], -1)
