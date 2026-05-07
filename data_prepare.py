import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

import pandas as pd

df = pd.read_csv('/home/vache/Projects/NLP/movie_rec_sys/prepraed_dataset/movie_lens_processed.csv')

X = df[['user', 'movie']].values
y = df['rating'].values

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)


class MovieDataset(Dataset):
    def __init__(self, users, movies, ratings):
        
        self.users = torch.tensor(users, dtype=torch.long)
        self.movies = torch.tensor(movies, dtype=torch.long)
        self.ratings =  torch.tensor(ratings, dtype= torch.float32)

    def __len__(self):
        return len(self.users)
    
    def __getitem__(self, index):
        return self.users[index], self.movies[index], self.ratings[index]
    

train_dataset = MovieDataset(X_train[:, 0], X_train[:, 1], y_train)
val_dataset = MovieDataset(X_val[:, 0], X_val[:, 1], y_val)

batch_size = 512
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)