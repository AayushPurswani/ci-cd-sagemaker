import argparse
import os
import time
import warnings

import cv2
import numpy
import torch
import yaml

from utils import util
from utils.dataset import resize

warnings.filterwarnings("ignore")


def load_model(weights, device):
    # The checkpoint pickles the full model object, so `nets` must be importable
    try:
        ckpt = torch.load(weights, map_location=device, weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only argument
        ckpt = torch.load(weights, map_location=device)
    model = ckpt['model'].float().fuse()
    if device.type == 'cuda':
        model.half()
    return model.eval()


def preprocess(image, input_size, device):
    sample, ratio, pad = resize(image, input_size, augment=False)
    sample = sample.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
    sample = torch.from_numpy(numpy.ascontiguousarray(sample)).unsqueeze(0).to(device)
    sample = sample.half() if device.type == 'cuda' else sample.float()
    return sample / 255, ratio, pad


@torch.no_grad()
def predict(model, image, args, device):
    sample, ratio, pad = preprocess(image, args.input_size, device)
    outputs = model(sample)
    outputs = util.non_max_suppression(outputs, args.conf_threshold, args.iou_threshold)
    detections = outputs[0].float()
    if detections.shape[0]:
        util.scale(detections[:, :4], sample.shape[2:], image.shape[:2], (ratio, pad))
    return detections


def draw(image, detections, names):
    for x1, y1, x2, y2, conf, cls in detections.tolist():
        label = f'{names[int(cls)]} {conf:.2f}'
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(image, p1, p2, (0, 255, 0), 2)
        cv2.putText(image, label, (p1[0], max(p1[1] - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default='./weights/best.pt', type=str)
    parser.add_argument('--image', default='', type=str, help='image path; random noise if empty')
    parser.add_argument('--output', default='output.jpg', type=str)
    parser.add_argument('--input-size', default=640, type=int)
    parser.add_argument('--conf-threshold', default=0.25, type=float)
    parser.add_argument('--iou-threshold', default=0.45, type=float)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f'torch {torch.__version__} | cv2 {cv2.__version__} | device {device}'
          + (f' ({torch.cuda.get_device_name(device)})' if device.type == 'cuda' else ''))

    with open(os.path.join('utils', 'args.yaml'), errors='ignore') as f:
        names = yaml.safe_load(f)['names']

    model = load_model(args.weights, device)
    print(f'loaded {args.weights}')

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise FileNotFoundError(args.image)
    else:
        print('no --image given, using a random noise image (expect zero or few detections)')
        image = numpy.random.randint(0, 255, (480, 640, 3), dtype=numpy.uint8)

    predict(model, image, args, device)  # warmup
    start = time.time()
    detections = predict(model, image, args, device)
    print(f'inference + NMS: {(time.time() - start) * 1000:.1f} ms, {detections.shape[0]} detections')

    for x1, y1, x2, y2, conf, cls in detections.tolist():
        print(f'  {names[int(cls)]:>15s} {conf:.2f}  [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]')

    cv2.imwrite(args.output, draw(image, detections, names))
    print(f'saved {args.output}')


if __name__ == "__main__":
    main()
