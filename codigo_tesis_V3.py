# -*- coding: utf-8 -*-
"""


@author: Miguel Alejandro Olvera Ramírez
"""
import pandas as pd
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from scipy import stats
import matplotlib.pyplot as plt
import time
from scipy.stats import chi2
from scipy.spatial.distance import mahalanobis
  #Cargar los archivos Excel
logrendimientos = r"C:\Users\molvr\OneDrive\Desktop\Tesis\Log_rendimientos.xlsx"
rendimientos = r"C:\Users\molvr\OneDrive\Desktop\Tesis\Rendimientos.xlsx"
df_log = pd.read_excel(logrendimientos, engine="openpyxl")
df_r = pd.read_excel(rendimientos, engine="openpyxl") 
# Convertir a valores numéricos (ignorando la primera fila si es cabecera de empresas)
log_numeric = df_log.iloc[1:].astype(float).values
r_numeric = df_r.iloc[1:].astype(float).values
# Calcular matrices de covarianza
cov_matrix_log = np.cov(log_numeric, rowvar=False)
cov_matrix_r = np.cov(r_numeric, rowvar=False)
P1=input("¿Desea realizar PCA?(s/n): ")
if P1=="s":
    # Eigen descomposición
    eigen_vals_log, eigen_vecs_log = np.linalg.eig(cov_matrix_log)
    eigen_vals_r, eigen_vecs_r = np.linalg.eig(cov_matrix_r)

    # Ordenar los pares (valor, vector) por magnitud de los eigenvalores
    eigen_pairs_log = [(np.abs(eigen_vals_log[i]), eigen_vecs_log[:, i]) for i in range(len(eigen_vals_log))]
    eigen_pairs_r = [(np.abs(eigen_vals_r[i]), eigen_vecs_r[:, i]) for i in range(len(eigen_vals_r))]

    eigen_pairs_log.sort(key=lambda x: x[0], reverse=True)
    eigen_pairs_r.sort(key=lambda x: x[0], reverse=True)

    # Seleccionar primeros 8 eigenvectores
    P_l = np.hstack([eigen_pairs_log[i][1].reshape(-1, 1) for i in range(8)])
    P_r = np.hstack([eigen_pairs_r[i][1].reshape(-1, 1) for i in range(8)])

    # Normalizar columnas
    P_l_normalized = P_l / np.sum(P_l, axis=0, keepdims=True)
    P_r_normalized = P_r / np.sum(P_r, axis=0, keepdims=True)

    # Proyecciones
    pca_log = np.dot(log_numeric, P_l_normalized)
    pca_r = np.dot(r_numeric, P_r_normalized)
    X1=pca_log
    X2=pca_r
else:
    X1=log_numeric
    X2=r_numeric
def qqplot_mahalanobis_df(X):
    X=pd.DataFrame(X)
    # Convertir a DataFrame si es Series o numpy 1D
    if isinstance(X, pd.Series):
        X = X.to_frame()
    elif isinstance(X, np.ndarray) and X.ndim == 1:
        X = pd.DataFrame(X, columns=['Var1'])

    n, p = X.shape

    mean = X.mean()
    cov = X.cov()

    if p == 1:
        mean = np.array([mean.values[0]])
        cov = np.array([[cov.values[0,0]]])
    else:
        mean = mean.values
        cov = cov.values

    cov_inv = np.linalg.inv(cov)

    dists = []
    for i in range(n):
        row = X.iloc[i].values
        diff = row - mean
        dist = diff.T @ cov_inv @ diff
        dists.append(dist)
    dists = np.array(dists)

    dists_sorted = np.sort(dists)
    chi2_q = chi2.ppf((np.arange(1, n+1) - 0.5) / n, df=p)

    plt.figure(figsize=(6,6))
    plt.plot(chi2_q, dists_sorted, 'o', label='Datos')
    plt.plot(chi2_q, chi2_q, 'r-', label='Distribución $\chi^2_p$')
    plt.xlabel('Cuantiles teóricos $\chi^2_p$')
    plt.ylabel('Cuantiles muestrales (Mahalanobis$^2$)')
    plt.title('Q-Q plot multivariado para DataFrame')
    plt.legend()
    plt.grid(True)
    plt.show()
#qqplot_mahalanobis_df(X1)

# ============================
# rf: ahora diaria (rf_anual/360)
# ============================
rf_anual = 5.0596/100          
rf = rf_anual / 360.0          

#definimos la funcion de marjowitz
def Markowitz(w, X, k):
    Sigma = np.cov(X, rowvar=False)
    mu = np.mean(X, axis=0)
    obj=-np.dot(mu,w)+(w.T@Sigma@w)*k
    return obj
#definimos la restriccion de Markowitz
def restriccionMarkowitz(A, w):
    unos = np.ones_like(w)
    restriccion = np.dot(unos, w) - A  # suma de pesos menos A
    return restriccion
#definimos la frontera eficiente
def FronteraEficiente(w,X):
    Sigma = np.cov(X, rowvar=False)
    obj=(w.T@Sigma@w)
    return obj
#definimos las restricciones
def restriccion1FE (w,X,r=rf):
    mu=np.mean(X, axis=0)
    r1=np.dot(w,mu)-r
    return r1
def restriccion2FE(A, w):
    unos = np.ones_like(w)
    r2 = np.dot(unos, w) - A  # suma de pesos menos A
    return r2
#Definimos Sharpe Ratio
def SharpeRatio(w,X,r=rf):
    Sigma = np.cov(X, rowvar=False)
    mu = np.mean(X, axis=0)
    t = 1 / (np.dot(mu - r, w))
    w=t*w
    obj=w.T@Sigma@w
    return obj
def RestriciconSR1(w,X,r=rf):
    mu = np.mean(X, axis=0)
    t = 1 / (np.dot(mu - r, w))
    w=t*w
    unos = np.ones_like(w)
    r1=np.dot(mu,w)-(r*np.dot(mu,unos))-1
    return r1
def  RestriciconSR2(w,X,A,r=rf):
    mu = np.mean(X, axis=0)
    t = 1 / (np.dot(mu - r, w))
    w=t*w
    unos = np.ones_like(w)
    r2=(np.dot(w,unos))/A
    return r2
def active_set(G, d,A,b,x0, tol=1e-8, max_iter=100):
   
    x = x0.copy()
    W = np.where(np.abs(A @ x - b) < tol)[0].tolist()  # Restricciones activas iniciales
    k = 0

    while k < max_iter:
        # Subproblema: minimizar 1/2 p^T Q p + (Qx + c)^T p sujeto a A_W p = 0
        c=A@x-b
        g=d+G@x
        AW = A[W] if W else np.empty((0, len(x)))
        
        # Resolver el sistema de KKT reducido:
        KKT_matrix = np.block([
            [G, AW.T],
            [AW, np.zeros((len(W), len(W)))]
        ])
        rhs = np.concatenate([g,c[W]])
        
        try:
            sol = np.linalg.solve(KKT_matrix, rhs)
        except np.linalg.LinAlgError:
            raise ValueError("El sistema KKT no es resoluble (singular).")
        
        pk = -sol[:len(x)]
        lambdas = sol[len(x):]
        
        # Caso 1: pk = 0
        if np.linalg.norm(pk) < tol:
            if all(lambdas >= -tol):
                return x  # Óptimo encontrado
            else:
                # Eliminar la restricción con λ más negativo
                j = W[np.argmin(lambdas)]
                W.remove(j)
        else:
            # Paso máximo sin violar restricciones
            alpha = 1
            blocking_constraints = []
            for i in range(A.shape[0]):
                if i in W:
                    continue
                Ai_pk = A[i] @ pk
                if Ai_pk < -tol:
                    alpha_i = (b[i] - A[i] @ x) / Ai_pk
                    if alpha_i < alpha:
                        alpha = alpha_i
                        blocking_constraints = [i]
            # Actualizar x y conjunto activo
            x = x + alpha * pk
            if blocking_constraints:
                W.append(blocking_constraints[0])
        k += 1

    raise ValueError("Número máximo de iteraciones alcanzado sin convergencia.")
    return x

def optimizacion(modelo,metodo,X,A=1,r=rf,k=1,u=0.5):
    Sigma = np.cov(X, rowvar=False)
    mu = np.mean(X, axis=0)
    n = X.shape[1]
    x0 = np.ones(n) / n
    if modelo=="M":
        if metodo=="CA":
            A_eq = np.ones((1, n))
            b_eq = np.array([A])
            x=active_set(2*Sigma*k,-mu,A_eq,b_eq,x0, tol=1e-8, max_iter=100)
        elif metodo == "PI":
            restricciones = {'type': 'eq', 'fun': lambda w: restriccionMarkowitz(A, w)}  
            bounds = None 
            res = minimize(Markowitz, x0, args=(X, k), method='trust-constr',
                   constraints=restricciones,jac="2-point",
                   options={'gtol':1e-4,"barrier_tol":1e-16, 'disp':False}) 
            x = res.x 
        elif metodo=="BL":
            # BL Markowitz: misma estructura, pero uso tau=0.99 como valor "elegido"
            u_tol=1e-2
            tau=0.99                        
            max_iter=1000
            def c_eq(w):
                return np.sum(w)-A
            def B(w,u):
                return Markowitz(w, X, k)+(1/(2*u))*c_eq(w)**2 
            def gradB(w,u):
                grad_f=-mu+2*k*(Sigma@w)
                grad_eq=(1/u)*c_eq(w)*np.ones_like(w)
                return grad_f+grad_eq
            w=x0.copy()
            for i in range(max_iter): 
                res = minimize(fun=lambda w_var: B(w_var,u),x0=w,jac=lambda w_var: gradB(w_var,u),method="Newton-CG",options={"xtol":1e-4, "disp":False}) 
                w = res.x 
                if u <u_tol: 
                    break 
                u *= tau 
            x = w           

    elif modelo=="F":
        if metodo=="CA":
            A_eq = np.vstack([np.ones(n), mu])
            b_eq = np.array([A, r])
            x = active_set(2 * Sigma, np.zeros(n), A_eq, b_eq, x0, tol=1e-16, max_iter=100)
        elif metodo == "PI": 
            # AQUÍ: la restricción de rendimiento ahora es desigualdad (>=)
            restricciones = [
                {'type': 'eq',   'fun': lambda w: restriccion2FE(A, w)},
                {'type': 'ineq', 'fun': lambda w: restriccion1FE(w, X, r)}   # CAMBIO: antes 'eq'
            ] 
            res = minimize(FronteraEficiente, x0, args=(X,), method='trust-constr',constraints=restricciones, jac="2-point", 
                           options={'gtol': 1e-4, "barrier_tol":1e-8,'disp': False}) 
            x = res.x
        elif metodo=="BL":
        
            u_tol=1e-8
            tau=0.99
            max_iter=1000
            def c_ineq(w):
                # usar mismo r que se pasa a la función optimizacion
                return restriccion1FE(w, X, r)         # CAMBIO: antes sin r explícito
            def c_eq(w):
                return restriccion2FE(A, w)
            def B_FE(w,u):
                ci = np.maximum(c_ineq(w), 1e-4) 
                # CAMBIO: signo de la parte de penalización
                return (FronteraEficiente(w, X) - u*np.log(ci) + (1/(2*u))*c_eq(w)**2)
            def grad_FE(w,u):
                gf=2*Sigma@w
                ci = np.maximum(c_ineq(w), 1e-4)  # Evita valores negativos 
                g_ineq = -u * (mu / (ci + 1e-4))  # grad de -u log(ci)
                ge = (1 / u) * c_eq(w) * np.ones_like(w)
                return gf + g_ineq+ge 
            w=x0.copy()
            for i in range (max_iter):
                res = minimize(fun=lambda w: B_FE(w, u),x0=w,jac=lambda w_var:grad_FE(w, u),method="Newton-CG",options={"xtol": 1e-4, "disp": False}) 
                w=res.x 
                if u < u_tol or np.linalg.norm(grad_FE(w, u)) < 1e-6: 
                   break
                u*=tau
            x=w
            
        
    elif modelo=="SR":
        if metodo=="CA":
            mu_exceso = mu - r * np.ones(n) 
            A_eq = np.vstack([mu_exceso, np.ones(n)]) 
            b_eq = np.array([1, A])  # Primera restricción Sharpe, segunda apalancamiento 
            x = active_set(2*Sigma, np.zeros(n), A_eq, b_eq, x0, tol=1e-8, max_iter=100) 
            t = (np.dot(np.ones(n), x))/A 
            x=x/t
        elif metodo == "PI": 
            def obj_SR(w):
                return w.T@Sigma@w
            restricciones = [{'type': 'eq', 'fun': lambda w: np.dot(mu - r, w) - 1},{'type': 'eq', 'fun': lambda w: np.sum(w) - A}]
            res = minimize(obj_SR, x0, method='trust-constr', constraints=restricciones, jac='2-point', options={'gtol':1e-4,"barrier_tol":1e-4, 'disp': False}) 
            x = res.x
            t = (np.dot(np.ones(n), x))/A 
            x=x/t
        elif metodo=="BL":
            u_tol=1e-8
            tau=0.99
            max_iter=50000
            def c_ineq(w): 
                ci= np.dot(np.ones_like(w),w)/A
                return ci
            def c_eq(w):
                ce=np.dot(mu,w)-(np.dot(np.ones_like(w),w)*rf)-1
                return ce
            def B_SR(w,u): 
                ci = c_ineq(w)
                ce = c_eq(w)
                # CAMBIO: corregir signo y uso de ce
                return w.T@Sigma@w - u*np.log(ci + 1e-8) + (1/(2*u))*ce**2
                    
            def grad_SR(w,u): 
                gf=2*Sigma@w
                ci = c_ineq(w)
                # grad(-u log(ci)) = -u * (e/(A*ci))
                g_ineq = -u * (np.ones_like(w)/(ci*A + 1e-8))
                ce = c_eq(w)
                # grad(ce) = mu - rf*e
                g_eq = (1/u)*ce*(mu - rf*np.ones_like(w))
                return gf + g_ineq + g_eq
            w=x0.copy()
            for i in range (max_iter): 
                res = minimize(fun=lambda w: B_SR(w, u),x0=w,
                               jac=lambda w_var:grad_SR(w, u),
                               method="Newton-CG",
                               options={"xtol": 1e-4, "disp": False})  
                w=res.x  
                if u < u_tol:  
                    break 
                u*=tau
            t = 1 / (np.dot(mu - r, w))
            x=t*w
            
    return x
def menu_modelo():
    print("Selecciona el modelo a optimizar:")
    print("M - Modelo de Markowitz (minimiza varianza con retorno esperado)")
    print("F - Frontera Eficiente (mínima varianza dado un retorno deseado)")
    print("SR -Mejor Sharpe Ratio ")
    
    modelo = input("Ingresa el código del modelo (M / F / SR): ").strip().upper()
    if modelo not in ["M", "F", "SR"]:
        raise ValueError("Modelo no reconocido. Usa M, F o SR.")
    return modelo
modelo=menu_modelo()
def menu_metodo():
    print("Selecciona el método de optimización:")
    print("CA - Método de Conjunto Activo")
    print("PI - Método de Puntos Interiores")
    print("BL -Barrera Logaritmica ")
    
    metodo = input("Ingresa el código del método (CA / PI / BL): ").strip().upper()
    if metodo not in ["CA", "PI", "BL"]:
        raise ValueError("Método no reconocido. Usa CA, PI o BL.")
    return metodo
metodo=menu_metodo()
x_optimo_l = optimizacion(modelo,metodo,X1, A=1, r=rf)
#print("Pesos óptimos log-rendimientos:", x_optimo_l)
x_optimo_r = optimizacion(modelo,metodo, X2, A=1, r=rf)
#print("Pesos óptimos rendimientos:", x_optimo_r)
rendimientol=np.dot(x_optimo_l,np.mean(X1, axis=0))
rendimienton=np.dot(x_optimo_r,np.mean(X2, axis=0))
# ============================
# Transformación inversa de PCA (si aplica)
# ============================
# Si usaste PCA, regresamos a pesos en activos originales
if P1 == "s":
    # P_l_normalized y P_r_normalized deben existir si se usó PCA
    x_optimo_l = P_l_normalized @ x_optimo_l
    x_optimo_r = P_r_normalized @ x_optimo_r

# Convertimos a numpy
x_optimo_l = np.array(x_optimo_l)
x_optimo_r = np.array(x_optimo_r)

# ============================
# Rendimientos esperados
# ============================
rendimientol = np.dot(x_optimo_l, np.mean(log_numeric, axis=0))
rendimienton = np.dot(x_optimo_r, np.mean(r_numeric, axis=0))

# ============================
# Cálculo del HHI (con exposición absoluta normalizada)
# ============================
w_abs_log = np.abs(x_optimo_l)
w_abs_rend = np.abs(x_optimo_r)

w_abs_log = w_abs_log / np.sum(w_abs_log)
w_abs_rend = w_abs_rend / np.sum(w_abs_rend)

HHI_log = np.sum(w_abs_log**2)
HHI_rend = np.sum(w_abs_rend**2)

# ============================
# Impresión de resultados
# ============================
print("\n===== RESULTADOS DEL PORTAFOLIO (ACTIVOS ORIGINALES) =====\n")

print("La ganancia esperada para los log-rendimientos es:",
      round(rendimientol * 10000, 2), "puntos básicos sobre la inversión inicial")
print("HHI (log-rendimientos):", round(HHI_log, 6))

print("\nLa ganancia esperada para los rendimientos es:",
      round(rendimienton * 10000, 2), "puntos básicos sobre la inversión inicial")
print("HHI (rendimientos):", round(HHI_rend, 6))

plt.figure(figsize=(12,6))

 #Histograma de pesos para log-rendimientos
plt.subplot(1, 2, 1)
plt.bar(range(len(x_optimo_l)), x_optimo_l, color='skyblue')
plt.title('Distribución de pesos óptimos (log-rendimientos)')
plt.xlabel('Activo')
plt.ylabel('Peso')
plt.grid(axis='y')

# Histograma de pesos para rendimientos
plt.subplot(1, 2, 2)
plt.bar(range(len(x_optimo_r)), x_optimo_r, color='salmon')
plt.title('Distribución de pesos óptimos (rendimientos)')
plt.xlabel('Activo')
plt.ylabel('Peso')
plt.grid(axis='y')

plt.tight_layout()
plt.show()
A_vals=np.linspace(1,2,10)
rendimientos_log = []
rendimientos_rend = []
for A_val in A_vals:
    try:
        # Optimización con log-rendimientos
        x_opt_l = optimizacion(modelo, metodo, X1, A=A_val, r=rf)
        r_l = np.dot(x_opt_l, np.mean(X1, axis=0))
        rendimientos_log.append(r_l)
        
        # Optimización con rendimientos
        x_opt_r = optimizacion(modelo, metodo, X2, A=A_val, r=rf)
        r_r = np.dot(x_opt_r, np.mean(X2, axis=0))
        rendimientos_rend.append(r_r)

    except Exception as e:
        print(f"Error con A = {A_val:.2f}: {e}")
        rendimientos_log.append(np.nan)
        rendimientos_rend.append(np.nan)

#Convertimos a numpy para evitar errores
rendimientos_log = np.array(rendimientos_log)
rendimientos_rend = np.array(rendimientos_rend)

# Graficar
plt.figure(figsize=(10,6))
plt.plot(A_vals, rendimientos_log * 10000, label='Log-rendimientos', marker='o')
plt.plot(A_vals, rendimientos_rend * 10000, label='Rendimientos', marker='s')
plt.xlabel("Nivel de apalancamiento A")
plt.ylabel("Rendimiento esperado (puntos básicos)")
plt.title(f"Rendimiento esperado vs Apalancamiento (Modelo {modelo}, Método {metodo})")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
k_vals = np.linspace(0.1, 5.1, 100)
rendimientos_log = []
rendimientos_rend = []

for k_val in k_vals:
    try:
        # Optimización con log-rendimientos
        x_opt_l = optimizacion(modelo, metodo, X1, A=1, r=rf, k=k_val)
        r_l = np.dot(x_opt_l, np.mean(X1, axis=0))
        rendimientos_log.append(r_l)
        x_opt_r = optimizacion(modelo, metodo, X2, A=1, r=rf, k=k_val)
        r_r = np.dot(x_opt_r, np.mean(X2, axis=0))
        rendimientos_rend.append(r_r)

    except Exception as e:
        print(f"Error con k = {k_val:.2f}: {e}")
        rendimientos_log.append(np.nan)
        rendimientos_rend.append(np.nan)

rendimientos_log = np.array(rendimientos_log)
rendimientos_rend = np.array(rendimientos_rend)

plt.figure(figsize=(10,6))
plt.plot(k_vals, rendimientos_log * 10000, label='Log-rendimientos', marker='o', markersize=3, linestyle='-')
plt.plot(k_vals, rendimientos_rend * 10000, label='Rendimientos', marker='s', markersize=3, linestyle='-')
plt.xlabel("Aversión al riesgo (k)")
plt.ylabel("Rendimiento esperado (puntos básicos)")
plt.title(f"Rendimiento esperado vs Aversión al riesgo (Modelo {modelo}, Método {metodo})")
plt.grid(True)
plt.legend()
plt.show()
