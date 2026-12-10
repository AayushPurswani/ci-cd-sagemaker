import argparse
import os

import cv2
import numpy
import pytest
import torch
import yaml

import inference
from nets import nn
from utils import util
from utils.dataset import resize

IMAGE = os.path.join('tests', 'assets', 'basketball.png')
WEIGHTS = os.path.join('weights', 'best.pt')
DEVICE = torch.device('cpu')  # CI runners usually have no GPU


@pytest.fixture(scope='module')
def model():
    return inference.load_model(WEIGHTS, DEVICE)


@pytest.fixture
def args():
    return argparse.Namespace(input_size=640, conf_threshold=0.25, iou_threshold=0.45)


def test_dummy():
    assert 1 + 1 == 2


def test_args_yaml_has_80_classes():
    with open(os.path.join('utils', 'args.yaml')) as f:
        params = yaml.safe_load(f)
    assert len(params['names']) == 80
    assert params['names'][0] == 'person'


def test_model_builds_and_runs_forward():
    model = nn.yolo_v8_n(80).eval()
    with torch.no_grad():
        outputs = model(torch.zeros(1, 3, 640, 640))
    # 4 box coords + 80 class scores, for 80*80 + 40*40 + 20*20 anchors
    assert outputs.shape == (1, 84, 8400)


def test_resize_pads_to_input_size():
    image = numpy.zeros((480, 1000, 3), dtype=numpy.uint8)
    resized, ratio, pad = resize(image, 640, augment=False)
    assert resized.shape == (640, 640, 3)
    assert ratio == (0.64, 0.64)


def test_nms_on_empty_prediction_returns_no_boxes():
    prediction = torch.zeros(1, 84, 8400)
    outputs = util.non_max_suppression(prediction, 0.25, 0.45)
    assert outputs[0].shape == (0, 6)


def test_weights_load(model):
    assert not model.training
    assert next(model.parameters()).dtype == torch.float32


def test_inference_on_noise_runs(model, args):
    image = numpy.random.randint(0, 255, (480, 640, 3), dtype=numpy.uint8)
    detections = inference.predict(model, image, args, DEVICE)
    assert detections.ndim == 2 and detections.shape[1] == 6


def test_inference_detects_people_in_sample_image(model, args):
    image = cv2.imread(IMAGE)
    assert image is not None, f'missing test image {IMAGE}'

    detections = inference.predict(model, image, args, DEVICE)

    classes = detections[:, 5].long().tolist()
    assert classes.count(0) >= 3, f'expected several people, got classes {classes}'

    # boxes must be mapped back inside the original image
    h, w = image.shape[:2]
    assert (detections[:, [0, 2]] <= w).all() and (detections[:, [1, 3]] <= h).all()
    assert (detections[:, :4] >= 0).all()
