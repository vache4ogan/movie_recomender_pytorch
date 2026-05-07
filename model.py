import torch
import torch.nn as nn



class RecommSys(nn.Module):
    def __init__(self, n_users, n_movies, embed_dim = 50):
        super().__init__()

        self.user_embed = nn.Embedding(n_users, embed_dim)

        self.movie_embed = nn.Embedding(n_movies, embed_dim)

        self.user_bias = nn.Embedding(n_users, 1)
        self.movie_bias = nn.Embedding(n_movies, 1)

        self.fc_layers = nn.Sequential(
            nn.Linear(embed_dim * 2, 128), # *2 потому что склеили два эмбеддинга
            nn.ReLU(),
            nn.Dropout(0.2),               # Чтобы не переобучалась
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)               # На выходе одно число (рейтинг)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, users, movies):

        u = self.user_embed(users)
        m = self.movie_embed(movies)

        x = torch.cat([u, m], dim=-1)

        out = self.fc_layers(x).squeeze()



        return self.sigmoid(out) * 5.0
    
