from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic


class TinyYoloV2Fused(TinyYoloV2FusedDynamic):
    """TinyYOLOv2 with BatchNorm folded into the convolutions (full channel widths).

    Same layers and state-dict keys as the course model without the bn* layers;
    the default of 20 classes matches the VOC-pretrained checkpoint.
    """

    def __init__(self, num_classes=20):
        super().__init__(num_classes=num_classes, channels=None)
