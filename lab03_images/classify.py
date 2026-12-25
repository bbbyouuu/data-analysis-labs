"""Reconstruction from the lab notes. Run with --check to test the local weights."""
from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


SEEDS = {32: [32026, 32027], 44: [44026, 44027, 44028], 56: [2026, 2027, 2028, 2029]}


class Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        stride = 1 if inputs == outputs else 2
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.downsample = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm2d(outputs))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.downsample(x))


class ResNet(nn.Module):
    def __init__(self, depth):
        super().__init__()
        count = (depth - 2) // 6
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        for index, width in enumerate((16, 32, 64), 1):
            blocks = [Block(max(16, width // 2), width)]
            blocks.extend(Block(width, width) for _ in range(count - 1))
            setattr(self, f'layer{index}', nn.Sequential(*blocks))
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        low = self.layer1(F.relu(self.bn1(self.conv1(x))))
        middle = self.layer2(low)
        logits = self.fc(self.layer3(middle).mean((2, 3)))
        return logits, F.adaptive_avg_pool2d(middle, 4).flatten(1)


def load_model(root, depth):
    model = ResNet(depth)
    path = root / 'models' / f'cifar10_resnet{depth}.pt'
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def batch(images, augment=False):
    pixels = []
    for image in images:
        if augment:
            image = ImageEnhance.Color(image).enhance(random.uniform(.8, 1.2))
            padded = np.pad(np.asarray(image), ((4, 4), (4, 4), (0, 0)), 'reflect')
            i, j = random.randrange(9), random.randrange(9)
            array = padded[i:i+32, j:j+32]
            if random.random() < .5:
                array = array[:, ::-1]
        else:
            array = np.asarray(image)
        pixels.append(array)
    x = torch.tensor(np.stack(pixels), dtype=torch.float32) / 255
    x = (x - torch.tensor([.4914, .4822, .4465])) / torch.tensor([.247, .243, .261])
    return x.permute(0, 3, 1, 2)


@torch.no_grad()
def evaluate(model, x, features=False):
    model.eval()
    results = []
    for chunk in x.split(64):
        logits, middle = model(chunk)
        flipped, _ = model(chunk.flip(3))
        if features:
            results.append(torch.cat((middle, logits), 1))
        else:
            results.append((logits.softmax(1) + flipped.softmax(1)) / 2)
    return torch.cat(results).numpy()


def tune(model, images, y, train, query, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.requires_grad_(False)
    model.layer3.requires_grad_(True)
    model.fc.requires_grad_(True)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=3e-4, weight_decay=1e-4)
    weights = (len(train) / np.bincount(y[train], minlength=10)) ** .35
    loss_fn = nn.CrossEntropyLoss(weight=torch.Tensor(weights), label_smoothing=.05)
    snapshots = []
    for epoch in range(30):
        model.layer3.train()
        model.fc.train()
        order = rng.permutation(train)
        for start in range(0, len(order), 24):
            ids = order[start:start+24]
            logits, _ = model(batch([images[i] for i in ids], augment=True))
            loss = loss_fn(logits, torch.as_tensor(y[ids], dtype=torch.long))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch >= 25:
            snapshots.append(evaluate(model, query))
    return np.mean(snapshots, axis=0)


def run(root):
    train = pd.read_csv(root / 'train.csv', dtype={'image_id': str})
    sample = pd.read_csv(root / 'sample_submission.csv', dtype={'image_id': str})
    y = train.label.to_numpy(dtype=np.int64)
    images = [Image.open(root / folder / f'{name}.png').convert('RGB')
              for folder, frame in [('train', train), ('test', sample)] for name in frame.image_id]
    x = batch(images)
    features = np.hstack([evaluate(load_model(root, depth), x, True) for depth in SEEDS])
    folds = StratifiedKFold(5, shuffle=True, random_state=2026)
    oof = np.zeros((len(y), 10))
    test_scores = []
    for fit, valid in folds.split(train, y):
        ids = np.r_[valid, len(y):len(images)]
        networks = []
        for depth, seeds in SEEDS.items():
            predictions = [tune(load_model(root, depth), images, y, fit, x[ids], seed)
                           for seed in seeds]
            networks.append(np.mean(predictions, axis=0))
        scores = np.mean(networks, axis=0)
        for label, beta in {3: .7, 2: .1, 5: .1, 6: .1}.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500))
            model.fit(features[fit], y[fit] == label)
            log_odds = model.decision_function(features[ids])
            scores[:, label] *= np.exp(beta * np.clip(log_odds, -12, 12))
        scores /= scores.sum(axis=1, keepdims=True)
        oof[valid] = scores[:len(valid)]
        test_scores.append(scores[len(valid):])
    pred = oof.argmax(1)
    print('Accuracy', accuracy_score(y, pred), 'Macro-F1', f1_score(y, pred, average='macro'))
    sample['label'] = np.mean(test_scores, axis=0).argmax(1)
    sample.to_csv(root / 'submission_rebuilt.csv', index=False, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.check:
        for depth in SEEDS:
            output = evaluate(load_model(args.data, depth), torch.zeros(2, 3, 32, 32))
            assert output.shape == (2, 10) and np.isfinite(output).all()
            print('ResNet', depth, 'OK')
    else:
        run(args.data)
