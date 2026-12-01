## Getting Started
>> Note: For the purpose of this assignment, we will working on the original CT Scans and preprocessed it ourselves.

To download the data, visit this website: [Click Here](https://www.kaggle.com/datasets/azaemon/preprocessed-ct-scans-for-covid19)

Alternative, you can download the dataset using Kaggle API (requires your own API keys):

```python3
import kagglehub

# Download latest version
path = kagglehub.dataset_download("azaemon/preprocessed-ct-scans-for-covid19")

print("Path to dataset files:", path)
```

