import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  

df = pd.read_csv("online_retail_II.csv")

df.drop(columns=['Description'], inplace=True)