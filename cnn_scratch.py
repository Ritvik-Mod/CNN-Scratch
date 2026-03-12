import numpy as np
from tqdm import tqdm

data = np.load("cifar10_processed.npz")
X_train = data["X_train"]
Y_train = data["Y_train"]

print(f"Loaded Data - X_train: {X_train.shape}")

def conv_single_step(a_slice, W, b):
    Z = np.sum(a_slice*W) + float(b)
    return Z

def conv_forward(A_prev, W, b, hparameters):
    m, n_H_prev, n_W_prev, n_C_prev = A_prev.shape
    f = W.shape[0]
    n_C_filter = W.shape[3]
    stride = hparameters["stride"]
    pad = hparameters["pad"]

    n_H = int(((n_H_prev+(2*pad)-f)/stride) + 1)
    n_W = int(((n_W_prev+(2*pad)-f)/stride) + 1)
    Z = np.zeros((m,n_H,n_W,n_C_filter))
    A_prev_pad = np.pad(A_prev,((0,0),(pad,pad),(pad,pad),(0,0)))
    
    for i in range(m):
        a_prev_pad = A_prev_pad[i,:,:,:]
        for h in range(n_H):
            vert_start = stride*h
            vert_end = vert_start + f
            for w in range(n_W):
                horiz_start = stride*w
                horiz_end = horiz_start + f
                for c in range(n_C_filter):
                    a_slice_prev = a_prev_pad[vert_start:vert_end,horiz_start:horiz_end,:]
                    weights = W[:,:,:,c]
                    bias = b[0,0,0,c]
                    Z[i,h,w,c] = np.sum(a_slice_prev*weights) + bias
    
    cache = (A_prev,W,b,hparameters)

    return Z,cache

def pool_forward(A_prev,hparameters,mode="max"):
    m, n_H_prev, n_W_prev, n_C_prev = A_prev.shape
    f = hparameters["f"]
    stride = hparameters["stride"]
    n_H = int(((n_H_prev-f)/stride) + 1)
    n_W = int(((n_W_prev-f)/stride) + 1)

    A = np.zeros((m,n_H,n_W,n_C_prev))

    for i in range(m):
        for h in range(n_H):
            vert_start = stride*h
            vert_end = vert_start + f
            for w in range(n_W):
                horiz_start = stride*w
                horiz_end = horiz_start + f
                for c in range(n_C_prev):
                    a_prev_slice = A_prev[i,vert_start:vert_end,horiz_start:horiz_end,c]
                    if mode=="max":
                        A[i,h,w,c] = np.max(a_prev_slice)
                    elif mode=="average":
                        A[i,h,w,c] = np.mean(a_prev_slice)
    
    cache = (A_prev,hparameters)

    return A,cache

def conv_backward(dZ,cache):
    A_prev, W, b, hparameters = cache

    m,n_H,n_W,n_C = dZ.shape
    m,n_H_prev,n_W_prev,n_C_prev = A_prev.shape
    f,f,n_C_prev,n_C = W.shape

    stride = hparameters["stride"]
    pad = hparameters["pad"]

    dA_prev = np.zeros((m,n_H_prev,n_W_prev,n_C_prev))
    dW = np.zeros((f,f,n_C_prev,n_C))
    db = np.zeros((1,1,1,n_C))

    A_prev_pad = np.pad(A_prev,((0,0),(pad,pad),(pad,pad),(0,0)),mode='constant',constant_values=(0,0))
    dA_prev_pad = np.pad(dA_prev,((0,0),(pad,pad),(pad,pad),(0,0)),mode='constant',constant_values=(0,0))

    for i in range(m):
        a_prev_pad = A_prev_pad[i,:,:,:]
        da_prev_pad = dA_prev_pad[i,:,:,:]
        for h in range(n_H):
            for w in range(n_W):
                for c in range(n_C):
                    vert_start = stride*h
                    vert_end = vert_start + f
                    horiz_start = stride*w
                    horiz_end = horiz_start + f

                    a_slice = a_prev_pad[vert_start:vert_end,horiz_start:horiz_end,:]
                    da_prev_pad[vert_start:vert_end,horiz_start:horiz_end,:] += W[:,:,:,c]*dZ[i,h,w,c]
                    dW[:,:,:,c] += a_slice*dZ[i,h,w,c]
                    db[:,:,:,c] += dZ[i,h,w,c]

        dA_prev[i,:,:,:] = da_prev_pad[pad:-pad,pad:-pad,:]
    
    return dA_prev, dW, db

def create_mask(x):
    return x==np.max(x)

def distribute(da,shape):
    n_H,n_W = shape
    average = da/(n_H*n_W)
    a = np.full(shape,average)
    return a

def pool_backward(dA, cache, mode="max"):
    A_prev,hparameters = cache
    m,n_H_prev,n_W_prev,n_C_prev = A_prev.shape
    m,n_H,n_W,n_C = dA.shape

    stride = hparameters["stride"]
    f = hparameters["f"]

    dA_prev = np.zeros((m,n_H_prev,n_W_prev,n_C_prev))

    for i in range(m):
        a_prev = A_prev[i,:,:,:]
        for h in range(n_H):
            for w in range(n_W):
                for c in range(n_C):
                    vert_start = stride*h
                    vert_end = vert_start + f
                    horiz_start = stride*w
                    horiz_end = horiz_start + f

                    if mode=="max":
                        a_prev_slice = a_prev[vert_start:vert_end,horiz_start:horiz_end,c]
                        mask = create_mask(a_prev_slice)
                        dA_prev[i,vert_start:vert_end,horiz_start:horiz_end,c] += mask*dA[i,h,w,c]
                    elif mode=="average":
                        da = dA[i,h,w,c]
                        shape=(f,f)
                        dA_prev[i,vert_start:vert_end,horiz_start:horiz_end,c] += distribute(da,shape)
    
    return dA_prev

def flatten_forward(A):
    m = A.shape[0]
    A_flat = A.reshape(m,-1)
    return A_flat

def relu(z):
    A = np.maximum(0,z)
    cache = z
    return A,cache

def relu_backward(dA,cache):
    Z = cache
    dZ = np.array(dA,copy=True)
    dZ[Z<=0] = 0
    return dZ

def linear_forward(A,W,b):
    Z = np.dot(A,W) + b
    cache = (A,W,b)
    return Z,cache

def linear_backward(dZ,cache):
    A_prev, W, b = cache
    m = A_prev.shape[0]

    dW = (1/m)*np.dot(A_prev.T,dZ)
    db = (1/m)*np.sum(dZ,axis = 0, keepdims=True)
    dA_prev = np.dot(dZ,W.T)

    return dA_prev, dW, db

def compute_cost(AL,Y):
    m = Y.shape[0]
    cost = -np.sum(Y*np.log(AL + 1e-8))/m
    return cost

def softmax(Z):
    e_z = np.exp(Z - np.max(Z,axis=1,keepdims=True))
    A = e_z/np.sum(e_z, axis = 1, keepdims=True)
    cache = Z
    return A,cache


def initialize_parameters():
    np.random.seed(3)
    parameters = {}
    
    parameters['W1'] = np.random.randn(3, 3, 3, 8).astype('float32') * np.sqrt(2./9.)
    parameters['b1'] = np.zeros((1, 1, 1, 8), dtype='float32')
    
    parameters['W2'] = np.random.randn(3, 3, 8, 16).astype('float32') * np.sqrt(2./72.)
    parameters['b2'] = np.zeros((1, 1, 1, 16), dtype='float32')
    

    parameters['W3'] = np.random.randn(1024, 128).astype('float32') * np.sqrt(2./1024.)
    parameters['b3'] = np.zeros((1, 128), dtype='float32')
    
    parameters['W4'] = np.random.randn(128, 10).astype('float32') * np.sqrt(2./128.)
    parameters['b4'] = np.zeros((1, 10), dtype='float32')
    
    return parameters

def update_parameters(parameters, grads, learning_rate):
    L = len(parameters)//2

    for l in range(1,(L+1)):
        parameters["W"+str(l)] -= learning_rate*grads["dW"+str(l)]
        parameters["b"+str(l)] -= learning_rate*grads["db"+str(l)]
    
    return parameters

def random_mini_batches(X, Y, mini_batch_size=64, seed=0):
    np.random.seed(seed)
    m = X.shape[0]
    mini_batches = []
    
    permutation = list(np.random.permutation(m))
    shuffled_X = X[permutation, :]
    shuffled_Y = Y[permutation, :]

    num_complete_minibatches = int(m / mini_batch_size)
    for k in range(0, num_complete_minibatches):
        mini_batch_X = shuffled_X[k * mini_batch_size : (k + 1) * mini_batch_size, :]
        mini_batch_Y = shuffled_Y[k * mini_batch_size : (k + 1) * mini_batch_size, :]
        mini_batch = (mini_batch_X, mini_batch_Y)
        mini_batches.append(mini_batch)
    
    if m % mini_batch_size != 0:
        mini_batch_X = shuffled_X[num_complete_minibatches * mini_batch_size :, :]
        mini_batch_Y = shuffled_Y[num_complete_minibatches * mini_batch_size :, :]
        mini_batch = (mini_batch_X, mini_batch_Y)
        mini_batches.append(mini_batch)
    
    return mini_batches

def initialize_adam(parameters):
    L = len(parameters) // 2
    v = {}
    s = {}
    
    for l in range(1, L + 1):
        v["dW" + str(l)] = np.zeros_like(parameters["W" + str(l)])
        v["db" + str(l)] = np.zeros_like(parameters["b" + str(l)])
        s["dW" + str(l)] = np.zeros_like(parameters["W" + str(l)])
        s["db" + str(l)] = np.zeros_like(parameters["b" + str(l)])
    
    return v, s

def update_parameters_with_adam(parameters, grads, v, s, t, learning_rate=0.001,
                                beta1=0.9, beta2=0.999, epsilon=1e-8):
    L = len(parameters) // 2
    v_corrected = {}
    s_corrected = {}
    
    for l in range(1, L + 1):
        v["dW" + str(l)] = beta1 * v["dW" + str(l)] + (1 - beta1) * grads["dW" + str(l)]
        v["db" + str(l)] = beta1 * v["db" + str(l)] + (1 - beta1) * grads["db" + str(l)]
        
        v_corrected["dW" + str(l)] = v["dW" + str(l)] / (1 - beta1**t)
        v_corrected["db" + str(l)] = v["db" + str(l)] / (1 - beta1**t)
        
        s["dW" + str(l)] = beta2 * s["dW" + str(l)] + (1 - beta2) * np.square(grads["dW" + str(l)])
        s["db" + str(l)] = beta2 * s["db" + str(l)] + (1 - beta2) * np.square(grads["db" + str(l)])
        
        s_corrected["dW" + str(l)] = s["dW" + str(l)] / (1 - beta2**t)
        s_corrected["db" + str(l)] = s["db" + str(l)] / (1 - beta2**t)
        
        parameters["W" + str(l)] -= learning_rate * v_corrected["dW" + str(l)] / (np.sqrt(s_corrected["dW" + str(l)]) + epsilon)
        parameters["b" + str(l)] -= learning_rate * v_corrected["db" + str(l)] / (np.sqrt(s_corrected["db" + str(l)]) + epsilon)

    return parameters, v, s

def model(X, Y, learning_rate=0.001, num_epochs=10, mini_batch_size=64):
    grads = {}
    costs = []
    seed = 0
    t = 0
    
    parameters = initialize_parameters()

    v, s = initialize_adam(parameters)
    
    hparams_conv = {"stride": 1, "pad": 1}
    hparams_pool = {"stride": 2, "f": 2}
    
    for i in range(num_epochs):
        seed += 1
        minibatches = random_mini_batches(X, Y, mini_batch_size, seed)
        epoch_cost = 0
        num_minibatches = len(minibatches)
        
        loop = tqdm(minibatches, desc=f"Epoch {i+1}/{num_epochs}")
        
        for minibatch in loop:
            (minibatch_X, minibatch_Y) = minibatch
            
            Z1, cache_Z1 = conv_forward(minibatch_X, parameters['W1'], parameters['b1'], hparams_conv)
            A1, cache_A1 = relu(Z1)
            P1, cache_P1 = pool_forward(A1, hparams_pool, mode="max")
            
            Z2, cache_Z2 = conv_forward(P1, parameters['W2'], parameters['b2'], hparams_conv)
            A2, cache_A2 = relu(Z2)
            P2, cache_P2 = pool_forward(A2, hparams_pool, mode="max")
            
            F2 = flatten_forward(P2)
            
            Z3, cache_Z3 = linear_forward(F2, parameters['W3'], parameters['b3'])
            A3, cache_A3 = relu(Z3)
            
            Z4, cache_Z4 = linear_forward(A3, parameters['W4'], parameters['b4'])
            AL, cache_AL = softmax(Z4)
            
            batch_cost = compute_cost(AL, minibatch_Y)
            epoch_cost += batch_cost / num_minibatches
            loop.set_postfix(cost=batch_cost)
            
            dZ4 = AL - minibatch_Y
            dA3, dW4, db4 = linear_backward(dZ4, (A3, parameters['W4'], parameters['b4']))
            
            dZ3 = relu_backward(dA3, cache_A3)
            dF2, dW3, db3 = linear_backward(dZ3, (F2, parameters['W3'], parameters['b3']))
            
            dP2 = dF2.reshape(P2.shape)
            
            dA2 = pool_backward(dP2, cache_P2, mode="max")
            dZ2 = relu_backward(dA2, cache_A2)
            dP1, dW2, db2 = conv_backward(dZ2, (P1, parameters['W2'], parameters['b2'], hparams_conv))
            
            dA1 = pool_backward(dP1, cache_P1, mode="max")
            dZ1 = relu_backward(dA1, cache_A1)
            dA0, dW1, db1 = conv_backward(dZ1, (minibatch_X, parameters['W1'], parameters['b1'], hparams_conv))
            
            grads['dW1'], grads['db1'] = dW1, db1
            grads['dW2'], grads['db2'] = dW2, db2
            grads['dW3'], grads['db3'] = dW3, db3
            grads['dW4'], grads['db4'] = dW4, db4
            
            t = t + 1
            parameters, v, s = update_parameters_with_adam(parameters, grads, v, s, t, learning_rate)
            
        print(f"Epoch {i+1} Final Cost: {epoch_cost:.4f}")

    return parameters

if __name__ == "__main__":
    
    SUBSET_SIZE = 2000
    print(f"Training on {SUBSET_SIZE} images (Speed Optimization)...")

    X_mini = X_train[:SUBSET_SIZE]
    Y_mini = Y_train[:SUBSET_SIZE]
    
    trained_params = model(X_mini, Y_mini, 
                           learning_rate=0.01, 
                           num_epochs=10, 
                           mini_batch_size=64)
    
    print("Saving trained parameters...")
    np.savez("trained_params.npz", **trained_params)
    print("Saved!")