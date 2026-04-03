#Kmeans case study
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
def main():
    df=pd.read_csv("student-mat.csv",delimiter=";")
    #extract the feature columns that we want 
    
    df1=df[["G1","G2","G3","studytime","failures","absences"]]
    print("Shape of df1 is ",df1.shape)


    ##Standard scale dataset
    scaler=StandardScaler()
    scaleddf=scaler.fit_transform(df1)
    scaleddf=pd.DataFrame(scaleddf)
    #print("Shape of scaleddf is",scaleddf.shape)
    #print(scaleddf)
    ##Train model
    wcss=[]
    k=[]
    for i in range(1,15):
        model=KMeans(n_clusters=i,random_state=42)
        model.fit(scaleddf)
        wcss.append(model.inertia_)
        k.append(i)

    #Visualize (optional step)
   # sns.lineplot(x=k,y=wcss)
    #plt.title("WCSS vs number of clusters")
    #plt.grid()
    #plt.show()

    #Lets train model for K=3
    finmodel=KMeans(random_state=42,n_clusters=3)
    finmodel.fit(scaleddf)
    cluster=finmodel.labels_
    
    df1["Clusters"]=cluster


    print("Below is the dataset with each cluster:\n\n",df1.head(20))
    print("Below are the cluster centers:\n",finmodel.cluster_centers_)
    df1.to_csv("TraniedStudentPerformance.csv")
    

    



if __name__=="__main__":
    main()