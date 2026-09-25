import torch

from scripts.centroid_tinybert_accuracy import quantize_q_input


def test_position_specific_q_input_quantization_uses_lowest_index_ties() -> None:
    books = [
        {
            "activation_scale": 0.5,
            "centroids": [[-2, -2], [0, 0], [2, 2], [2, 2]],
        },
        {
            "activation_scale": 1.0,
            "centroids": [[-4, 1], [3, 1], [7, 7], [-7, -7]],
        },
    ]
    value = torch.tensor([[[0.9, 1.1, 2.7, 1.2]]])
    got = quantize_q_input(value, books, chunk=1)
    expected = torch.tensor([[[1.0, 1.0, 3.0, 1.0]]])
    torch.testing.assert_close(got, expected)
