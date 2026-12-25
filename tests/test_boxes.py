import numpy as np

from aquavision.boxes import cxcywh_to_xyxy, iou_matrix, xyxy_to_cxcywh


def test_iou_by_hand():
    a = [[0, 0, 10, 10]]
    b = [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [10, 0, 20, 10]]
    assert np.allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0, 0.0]])


def test_iou_of_empty_and_degenerate_boxes():
    assert iou_matrix(np.empty((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)
    assert iou_matrix([[3, 3, 3, 3]], [[3, 3, 3, 3]])[0, 0] == 0


def test_conversions_are_inverse():
    boxes = np.array([[1.0, 2.0, 11.0, 7.0], [0.0, 0.0, 3.0, 9.0]])
    assert np.allclose(cxcywh_to_xyxy(xyxy_to_cxcywh(boxes)), boxes)
