from model import RecommSys
from data_prepare import df, train_loader, val_loader

import torch
import torch.optim as optim
import torch.nn as nn


n_us = df['user'].nunique()
n_mov = df['movie'].nunique()

device = torch.device('cuda')


model = RecommSys(n_us, n_mov, embed_dim=32)


model = model.to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs =10


for epoch in range(epochs):
    model.train()
    total_loss = 0

    for users, movies, ratings in train_loader:
        users, movies, ratings = users.to(device), movies.to(device), ratings.to(device)


        optimizer.zero_grad()
        
        pred = model(users, movies).squeeze()

        loss = criterion(pred, ratings)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    val_loss = 0
    with torch.no_grad():

        for users, movies, ratings in val_loader:
            users, movies, ratings = users.to(device), movies.to(device), ratings.to(device)
            preds = model(users, movies).squeeze()

            val_loss += criterion(preds, ratings).item()
            
    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")



