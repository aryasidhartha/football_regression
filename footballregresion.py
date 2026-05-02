import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv('data.csv')
print(data)
plt.scatter(data.dribbles_completed, data.dribbles_attempted)
plt.show()

def loss_function(m,b, points):
    total_error = 0
    for i in range (len(points)):
        x = points.iloc[i].dribbles_completed
        y = points.iloc[i].dribbles_attempted
        total_error += (y - (m*x + b))**2
    return total_error / float(len(points))# not required for regression line.

def gradient_descent(m_now,b_now,points,L):
    m_gradient = 0                 
    b_gradient = 0

    n = len(points)
    for i in range (n):
        
        x = points.iloc[i].dribbles_completed
        y = points.iloc[i].dribbles_attempted
        
        m_gradient += -(2/n)*x*(y-(m_now *x + b_now))
        b_gradient += -(2/n)*(y-(m_now *x + b_now))
    m = m_now - m_gradient * L
    b = b_now - b_gradient * L
    return m, b
    
m = 0
b = 0
L = 0.0001
epochs = 200

for i in range(epochs):
    m,b = gradient_descent(m,b,data,L)
print (m,b)

plt.scatter(data.dribbles_completed, data.dribbles_attempted, color ="black")

best_dribbler = data.loc[data['success_rate'].idxmax()]
plt.scatter(best_dribbler.dribbles_completed, best_dribbler.dribbles_attempted, color="blue")
plt.annotate(best_dribbler.player_name, (best_dribbler.dribbles_completed, best_dribbler.dribbles_attempted), textcoords="offset points", xytext=(10,-5), color="blue", fontweight='bold')

plt.plot (list(range(0,200)),[m*x+b for x in range(0,200)], color="red")
plt.show()