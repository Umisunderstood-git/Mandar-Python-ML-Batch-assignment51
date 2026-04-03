import pandas as pd


df1=pd.read_csv("TraniedStudentPerformance.csv")
print(df1)

df1["Clusters"]=df1["Clusters"].map({0:"Struggling Student",1:"Average Students",2:"Excellent Students"})

print(df1.head())

df1.to_csv("Kmeans_applied-studentsoln.csv")
