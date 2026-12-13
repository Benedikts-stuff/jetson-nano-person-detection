import argparse
import time
import os
import torch
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Util.checkpoints import channels_of, state_dict_of

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def gstreamer_pipeline(sensor_id=0, capture_width=1280, capture_height=720, display_width=224, display_height=224, framerate=30, flip_method=0):
    # CSI camera pipeline for the Jetson Nano, adapted from the JetsonHacks CSI-Camera example
    # (MIT License, Copyright (c) JetsonHacks); see THIRD_PARTY_NOTICES.md
    return (
        "nvarguscamerasrc sensor-id=%d ! "
        "video/x-raw(memory:NVMM), width=(int)%d, height=(int)%d, framerate=(fraction)%d/1 ! "
        "nvvidconv flip-method=%d ! "
        "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink"
        % (sensor_id, capture_width, capture_height, framerate, flip_method, display_width, display_height)
    )


# ImageNet statistics, as in A.Normalize of the training and validation transforms
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def preprocess(frame_rgb, device):
    """HxWx3 uint8 RGB frame -> normalised 1x3xHxW float tensor."""
    input_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
    input_tensor = (input_tensor - MEAN) / STD
    return input_tensor.unsqueeze(0).to(device)


def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    model = TinyYoloV2FusedDynamic(num_classes=1, channels=channels_of(checkpoint)).to(device)
    model.load_state_dict(state_dict_of(checkpoint))
    model.eval()
    return model


def main(model_path, res=224, threshold=0.3):
    import cv2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)

    print(f"Starting live demo ({res}x{res})...")
    cap = cv2.VideoCapture(gstreamer_pipeline(display_width=res, display_height=res), cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        print("Error: could not open the camera")
        exit()

    now = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            input_tensor = preprocess(frame_rgb, device)

            with torch.no_grad():
                output = model(input_tensor, yolo=True)

            detections = output.view(-1, 6)
            for box in detections[detections[:, 4] > threshold]:
                cx, cy, w, h, conf, _ = box.tolist()

                x1, y1 = int((cx-w/2)*res), int((cy-h/2)*res)
                x2, y2 = int((cx+w/2)*res), int((cy+h/2)*res)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"P: {conf:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            dt = time.time() - now
            now = time.time()
            fps_val = int(1/dt) if dt > 0 else 0
            cv2.putText(frame, f"FPS: {fps_val} (Res: {res})", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Jetson High Speed Demo", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Live person detection from the Jetson Nano CSI camera.")
    p.add_argument("--checkpoint", default=os.path.join(SCRIPT_DIR, "StateDicts", "pruned_checkpoint_30pct.pt"),
                   help="person-only checkpoint: pruned ({'sd', 'cfg'}) or full-width state dict")
    p.add_argument("--res", type=int, default=224, help="square input resolution fed to the model")
    p.add_argument("--threshold", type=float, default=0.3, help="objectness threshold for drawing a box")
    a = p.parse_args()
    main(a.checkpoint, a.res, a.threshold)
