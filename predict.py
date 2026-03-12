import numpy as np
import matplotlib.pyplot as plt
from cnn_scratch import conv_forward, relu, pool_forward, flatten_forward, linear_forward, softmax

print("Loading trained parameters")
params = np.load("trained_params.npz")
parameters = {k: v for k, v in params.items()}

data = np.load("cifar10_processed.npz")
X_test = data["X_test"]
Y_test = data["Y_test"]

label_map = {0: "airplane", 1: "auto", 2: "bird", 3: "cat", 4: "deer",
             5: "dog", 6: "frog", 7: "horse", 8: "ship", 9: "truck"}

def predict(X, parameters):
    W1, b1 = parameters['W1'], parameters['b1']
    W2, b2 = parameters['W2'], parameters['b2']
    W3, b3 = parameters['W3'], parameters['b3']
    W4, b4 = parameters['W4'], parameters['b4']
    
    hparams_conv = {"stride": 1, "pad": 1}
    hparams_pool = {"stride": 2, "f": 2}
    
    Z1, _ = conv_forward(X, W1, b1, hparams_conv)
    A1, _ = relu(Z1)
    P1, _ = pool_forward(A1, hparams_pool, mode="max")
    
    Z2, _ = conv_forward(P1, W2, b2, hparams_conv)
    A2, _ = relu(Z2)
    P2, _ = pool_forward(A2, hparams_pool, mode="max")
    
    F2 = flatten_forward(P2)
    
    Z3, _ = linear_forward(F2, W3, b3)
    A3, _ = relu(Z3)
    
    Z4, _ = linear_forward(A3, W4, b4)
    AL, _ = softmax(Z4)
    
    return AL

indices = np.random.choice(len(X_test), 5, replace=False)
X_sample = X_test[indices]
Y_sample = Y_test[indices]

probs = predict(X_sample, parameters)
predictions = np.argmax(probs, axis=1)
true_labels = np.argmax(Y_sample, axis=1)

print("\n--- PREDICTION RESULTS ---")
for i in range(5):
    pred_name = label_map[predictions[i]]
    true_name = label_map[true_labels[i]]
    confidence = probs[i][predictions[i]] * 100
    
    is_correct = "Correct" if predictions[i] == true_labels[i] else "Incorrect"
    print(f"Image {i+1}: True: {true_name:<10} | Pred: {pred_name:<10} ({confidence:.1f}%) {is_correct}")

print("\nCalculating accuracy on 100 test images")
probs_all = predict(X_test[:100], parameters)
preds_all = np.argmax(probs_all, axis=1)
true_all = np.argmax(Y_test[:100], axis=1)
acc = np.mean(preds_all == true_all) * 100
print(f"Test Set Accuracy: {acc:.2f}%")