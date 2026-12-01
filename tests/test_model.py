
import torch
from torch import nn

from src.models.blocks import ConvBlock
from src.models.classifier import ClassificationHead
from src.models.neurolensnet import NeuroLensNet


def test_conv_block():

    block = ConvBlock(3, 32)
    block.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = block(x)

    assert output.shape == (2, 32, 112, 112)


def test_classification_head():

    classifier = ClassificationHead()
    classifier.eval()

    x = torch.randn(2, 256, 14, 14)

    with torch.no_grad():
        output = classifier(x)

    assert output.shape == (2, 2)


def test_model_output_shape():

    model = NeuroLensNet()
    model.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (2, 2)


def test_parameter_count():

    model = NeuroLensNet()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert parameters == 422050


def test_finite_outputs():

    model = NeuroLensNet()
    model.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = model(x)

    assert torch.isfinite(output).all()


def test_eval_determinism():

    model = NeuroLensNet()
    model.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output1 = model(x)
        output2 = model(x)

    assert torch.allclose(output1, output2)


def test_training_step():

    torch.manual_seed(42)

    model = NeuroLensNet()
    model.train()

    x = torch.randn(2, 3, 224, 224)
    labels = torch.tensor([0, 1])

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    initial_weights = [
        p.detach().clone()
        for p in model.parameters()
    ]

    optimizer.zero_grad()

    logits = model(x)
    loss = criterion(logits, labels)

    assert torch.isfinite(loss)

    loss.backward()

    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()

    optimizer.step()

    weights_updated = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            initial_weights,
            model.parameters()
        )
    )

    assert weights_updated
