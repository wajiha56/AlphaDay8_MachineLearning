import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

print("--- INITIALIZING AI PREDICTION ENGINE ---")

# 1. THE HISTORICAL DATA
data = {
    'Marketing_Spend_X': [100, 200, 300, 400, 500],
    'Total_Sales_y': [300, 550, 900, 1150, 1500]
}
df = pd.DataFrame(data)

# 2. PREPARING THE DATA
X = df[['Marketing_Spend_X']] 
y = df['Total_Sales_y']

# 3. TRAINING THE AI BRAIN
print("Training the Machine Learning Model...")
model = LinearRegression()
model.fit(X, y)
print("Training Complete.\n")

# 4. PREDICTING THE FUTURE
future_spend = [[650]]
predicted_sales = model.predict(future_spend)

print(f"QUESTION: If we spend $650 on Marketing, what will Sales be?")
print(f"AI PREDICTION: ${predicted_sales[0]:.2f} in Total Sales")

# 5. VISUALIZING THE AI's LOGIC
plt.scatter(X, y, color='blue', label='Historical Data (The Past)')
plt.plot(X, model.predict(X), color='red', label='AI Trend Line (The Logic)')
plt.scatter(650, predicted_sales, color='green', marker='*', s=200, label='AI Future Prediction')

plt.title("AI Sales Prediction Model")
plt.xlabel("Marketing Spend ($)")
plt.ylabel("Total Sales ($)")
plt.legend()
plt.grid(True)

print("\nGenerating AI Visual Graph... Please close the graph to exit.")
plt.show()