import time
import platform
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import timm

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

def benchmark_pytorch():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n🔴 PyTorch Benchmark - Device: {device}")

    model = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    transform = T.Compose([
        T.Resize(224),
        T.ToTensor()
    ])

    train_dataset = datasets.FakeData(transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    model.train()
    start = time.time()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx == 50:
            break
    end = time.time()
    print(f"✅ PyTorch (MPS): Time for 51 batches: {end - start:.2f} sec")

def benchmark_tensorflow():
    print(f"\n🔵 TensorFlow Benchmark - Device: {tf.config.list_physical_devices('GPU')}")

    model = Sequential([
        MobileNetV2(include_top=False, input_shape=(224, 224, 3), weights=None),
        GlobalAveragePooling2D(),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer=Adam(1e-3), loss='sparse_categorical_crossentropy')

    x = tf.random.uniform((1600, 224, 224, 3))
    y = tf.random.uniform((1600,), maxval=10, dtype=tf.int32)

    start = time.time()
    model.fit(x, y, batch_size=32, epochs=1, verbose=0)
    end = time.time()
    print(f"✅ TensorFlow-metal: Time for 1 epoch: {end - start:.2f} sec")

if __name__ == "__main__":
    print(f"🖥️  Running on: {platform.machine()} - macOS {platform.mac_ver()[0]}")
    benchmark_pytorch()
    benchmark_tensorflow()
