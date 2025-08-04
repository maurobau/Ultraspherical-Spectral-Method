import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import dct
import math
from scipy.linalg import toeplitz,hankel,solve
#This code solves y*y''+x*(1-x)**-0.5=0   y'(0)=0  and y(1)=0

#Chebyshev collocation
def grid(N,x_end):
    x =np.cos(np.pi * np.arange(N)/ (N-1))
    x = (x + 1) * (x_end / 2)          #Scaling to [0,1] domain
    return x

#Creates D matrix for ultraspherical
def D_matrix(N,lam):
    D = np.zeros((N,N))
    if lam ==0:
        for i in range(N-1):
            if i == 0:
                D[0,1]=1
            else:
                if i+1 < N:
                    D[i,i+1]=i+1
        return D
    else:
        lam_calc = lam
        for i in range(N-1):
            D[i,lam_calc] = lam_calc
            lam_calc +=1
            if lam_calc+1 > N:
                break
    return D*(2**(lam-1)*math.factorial(lam-1))

#Conversion factor S      
def S_matrix(N,lam):
    S = np.zeros((N,N))
#Creates the S0
    if lam == 0:
        for i in range(N):
            if i == 0 :
                S[0,0]=1   
                S[0,2]=-0.5
            else:
                S[i,i]=0.5
                if i+2 < N:
                    S[i,i+2]=-0.5
    else:
#Creates S_lambda
        for i in range(N):
            if i == 0 :
                S[0,0]=1   
                S[0,2]=-lam/(lam+2)
            else:
                S[i,i]=lam/(lam+i)
            if i+2 < N:
                S[i,i+2]=-lam/(lam+i+2)
    return S

#Creates operator Matrix
def M_matrix(a,lam):

#Creates M0 for coefficients that are in Chebyshev T
    if lam == 0:
        a = a/2
        a1 = a
        a2 = a[1:]
        M = toeplitz(a1,a1)
        M[0,0] = M[0,0]*2
        H = hankel(a2)
        M[1:,:-1] = M[1:,:-1]+H
        return M
    
# Creates M1 for coefficients that are in Chebyshev U^1
    if lam == 1:
        M = toeplitz(a,a)/2
        M[0,0]=M[0,0]*2
        H = hankel(a[2:]/2)
        M[:-2,:-2]= M[:-2,:-2] - H
        return M
     
#Creates Mlam  for coefficients that are in Chebyshev U^lam
    if lam > 1:
        #Transforms coefficients into lam-1
        S = np.identity(len(a))
        for s in range(0,lam-1):
            S = S_matrix(len(a),s) @ S
        a = S @ a

        m = len(a)*2
        #Creates Mx matrix
       # Superdiagonal
        Mx = np.zeros((m,m))
        Mx[0,1] = 1
        for i in range(1,m-1):
            Mx[i,i+1] = (2*lam + (i-1)) / (2*(lam+1 + (i-1)))

        # Subdiagonal
        for k in range(1,m):
            Mx[k,k-1] = k / (2*(lam-1 + k))

        M_0 = np.identity(m)    
        M_1 = 2*lam*Mx

        #Three term recurrence
        M = a[0] *  M_0 
        M = M + a[1]*M_1
        for j in range(1,len(a)-2):
            M_2 = 2*(j+lam)/(lam+1)*Mx@M_1 - (j+2*lam-1)/(j+1)*M_0
            M = M + a[j+1]*M_2
            M_0 = M_1
            M_1 = M_2
            tail = a[j+2:]
            if len(tail) > 0 and np.max(np.abs(tail)) < 2.2204e-16:
                break
        M = M[0:len(a),0:len(a)]
        return M

 #Creates boundary conditions matrix
def boundary(N):
    B = np.zeros((2,N))
    for i in range(1,N):  
          B[0,i-1]=(-1)**(i+1)*i**2   #Newman condition 
          B[1,i-1]=(1)**i             #Left condition
    return B

#Grid to coefficient Transformation
def T_coef(xg):
    N = xg.size
    xc=(dct(xg,type=1))/(N-1)
    xc[0] /= 2
    xc[-1] /= 2
    return xc

#Coefficient to grid Transformation
def T_grid(xc):
    xc = xc.copy()
    xc[1:-1] *= 0.5
    xg = dct(xc, type=1)
    return xg

def build_lhs(lhs):
    lhs = lhs[:-len(B),:]    #Remove las rows
    lhs = np.vstack((B, lhs))   #Apply boundary conditions
    return lhs

def build_rhs(rhs):
    rhs = rhs[:-len(B)]
    rhs = np.hstack(([0, 0], rhs))  # BCs
    return rhs

def build_G(y,x):
    epsilon = 1e-20
    term = np.maximum(1 - x, epsilon)
    f= x*(term)**(-0.8)
    M_y = M_matrix(y,2)
    lhs = M_y @ (D2 @ y)
    rhs = S1 @ S0 @ T_coef(f)
    G = lhs + rhs
    G = build_rhs(G)
    return G


################   Solution   ####################
################   Solution   ####################

#Conditions and process
N =5
x_end = 1  
x =grid(N,x_end)
D2 = D_matrix(N,2)
D0 = D_matrix(N,0)
S1 = S_matrix(N,1)
S0 = S_matrix(N,0)
B = boundary(N)


#Initial guess
y = (x**2)-1
y = T_coef(y)
max_it = 80


for it in range(max_it):  
#This wont work because F has to be a vector, meaning I need a solution
    G = build_G(y,x)
    J = M_matrix(y,2)@D2 + M_matrix(D2@y,0)@S1@S0
    J = build_lhs(J)  #Implemennt freichet boundary conditions  
    
    dy = solve(J,-G)
    print(f'Step:{it}, Convergence={np.linalg.norm(G):.3e}')      
    y += dy
    
y = T_grid(y)
#Plot
plt.plot(x,y)
plt.show()
