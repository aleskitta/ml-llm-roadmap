import random

class CustomDataset():
    def __init__(self, features, labels):
        if len(features) != len(labels):
            raise ValueError("wrong lengths")
        
        self.features = features
        self.labels = labels
    
    def __len__(self):
       return len(self.features) 
    
    def __getitem__(self, idx):
        return (self.features[idx], self.labels[idx]) 
    
    def __repr__(self):
        return f'CustomDataset(samples={len(self)})'
        
class DataLoader():
    def __init__(self, dataset, batch_size: int = 1, shuffle: bool = False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size
    
    def __iter__(self):
        inds = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(inds)
            
        for start_i in range(0, len(self.dataset), self.batch_size):
            batch_part = inds[start_i : start_i + self.batch_size]
            batch_features = []
            batch_labels = []
            for i in batch_part:
                x, y = self.dataset[i] 
                batch_features.append(x)
                batch_labels.append(y)
                
            yield (batch_features, batch_labels)

X = [
    [50, 3, 2], [35, 1, 1], [80, 9, 3], [65, 9, 3], [31, 3, 1],
    [45, 3, 2], [28, 7, 1], [78, 8, 3], [45, 6, 2], [49, 7, 2],
    [40, 4, 1], [84, 9, 3], [82, 4, 3], [37, 12, 1], [30, 2, 1],
    [67, 8, 3], [59, 12, 2], [51, 9, 2], [33, 8, 1], [53, 8, 2],
    [89, 2, 3], [90, 11, 3], [51, 11, 2], [77, 15, 3], [52, 9, 2]
]  # площадь, этаж, количество комнат

y = [
    100, 70, 160, 129, 72,
    88, 68, 162, 95, 100,
    83, 161, 168, 84, 59,
    129, 115, 114, 63, 108,
    177, 184, 100, 150, 114
]  # цена тыс. $


my_dataset = CustomDataset(X, y)
my_loader = DataLoader(my_dataset, batch_size=4, shuffle=True)

print(len(my_loader))

for batch_num, (bx, by) in enumerate(my_loader):
    print(f"Батч {batch_num + 1}: признаков = {len(bx)}, меток = {len(by)}")
