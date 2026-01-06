import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy.interpolate import griddata
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


def naca(nacadigits, n_points = 200, cosine_spacing = True):
    chord = 1
    num_pan = n_points - 1
    m = int(nacadigits[0])/100.0
    p = int(nacadigits[1])/10.0
    t = int(nacadigits[-2:])/100.0

    if cosine_spacing == False:
        xc = np.linspace(0, 1, n_points)
    else:
        angles = np.linspace (0, np.pi, n_points)
        xc = (1-np.cos(angles))/2

    if m == 0:
        yc = np.zeros_like(xc)
        dyc_dx = np.zeros_like(xc)
    else:
        yc = np.where(
            xc < p,
            m/(p**2)*(2*p*xc - xc**2),
            m/((1-p)**2)*(1 - 2*p + 2*p*xc - xc**2)
        )
        dyc_dx = np.where(
            xc < p,
            2*m/(p**2)*(p - xc),
            2*m/((1-p)**2)*(p - xc)
        )
    theta = np.arctan(dyc_dx)

    yt = t/0.2 * (0.2969*xc**0.5 - 0.126*xc - 0.3516*xc**2 + 0.2843*xc**3 -0.1036*xc**4)

    xu = xc - yt*np.sin(theta) #arrays
    xl = xc + yt*np.sin(theta)
    yu = yc + yt*np.cos(theta)
    yl = yc - yt*np.cos(theta)

    return xu, xl, yu, yl

def source_analyse_naca(nacadigits, V_fs, V_a):
    xu, xl, yu, yl = naca(nacadigits)

    XB = np.concatenate((xu, xl[::-1]))
    YB = np.concatenate((yu, yl[::-1]))

    num_pan = len(XB) - 1

    XC = np.zeros(num_pan)
    for i in range(num_pan):
        XC[i] = (XB[i] + XB[i+1])/2
    YC = np.zeros(num_pan)
    for i in range(num_pan):
        YC[i] = (YB[i] + YB[i+1])/2

    phi_panels = np.zeros(num_pan)
    sigma_panels = np.zeros(num_pan)
    beta_panels = np.zeros(num_pan)
    s_panels = np.zeros(num_pan)

    for i in range(num_pan):
        dx = XB[i+1] - XB[i]
        dy = YB[i+1] - YB[i]
        s_panels[i] = (dx**2+dy**2)**0.5

        phi_panels[i] = np.arctan2(dy, dx) 
        if phi_panels[i] < 0:
            phi_panels[i] += 2*np.pi

        sigma_panels[i] = np.arctan2(dy, dx) + np.pi/2
        beta_panels[i] = sigma_panels[i] - V_a

    def computeInfCoeff(i, j):
        A = -1*(XC[i]-XB[j])*np.cos(phi_panels[j]) - (YC[i]-YB[j])*np.sin(phi_panels[j])
        B = (XC[i]-XB[j])**2 + (YC[i]-YB[j])**2
        C = np.sin(phi_panels[i] - phi_panels[j])
        D = -1*(XC[i]-XB[j])*np.sin(phi_panels[i]) + (YC[i]-YB[j])*np.cos(phi_panels[i])
        E = (B - A**2)**0.5
        if (E == 0 or np.iscomplex(E) or np.isnan(E) or np.isinf(E)):
             I = 0                                                    # if E term is invalid
        else:
            I = C/2*np.log(((s_panels[j])**2 + 2*A*s_panels[j] + B)/B) + ((D - A*C)/E)*(np.arctan2((s_panels[j]+A), E) - np.arctan2(A, E))

        return I
        
    B = np.zeros((num_pan, 1))

    for i in range(num_pan):
        B[i] = -1*V_fs*2*np.pi*np.cos(beta_panels[i])

    A = np.zeros((num_pan, num_pan))
    for i in range(num_pan): #analysing the ith panel
        for j in range(num_pan): #the influence of the jth panel on the ith panel
            if i == j:
                A[i, j] = np.pi
            else:
                A[i, j] = computeInfCoeff(i, j)

    source_strengths = np.linalg.solve(A, B)
    

    total = 0
    for i in range(num_pan):
        total += source_strengths[i]*s_panels[i] #total source strength
    
    return source_strengths, XC, YC, s_panels, XB, YB, phi_panels

def plotsourcepanel(nacadigits, V_fs, V_a):
    source_strengths, XC, YC, s_panels, XB, YB, phi_panels = source_analyse_naca(nacadigits, V_fs, V_a)
    dx = 0.025
    XXX, YYY =  np.meshgrid(np.arange(-1, 2+dx, dx), np.arange(-0.5, 0.5+dx, dx))

    U = np.zeros(np.shape(XXX)) #x direction
    V = np.zeros(np.shape(XXX)) #y direction

    XC = XC.flatten()           #shape: (N_panels,)
    YC = YC.flatten()
    xj = XB[:-1].flatten()
    yj = YB[:-1].flatten()
    s = s_panels.flatten()
    phi = phi_panels.flatten()

    #finding the distances
    dx = XXX[:, :, None] - xj[None, None, :]
    dy = YYY[:, :, None] - yj[None, None, :]

    #terms for the geometric integral
    A = -dx * np.cos(phi[None, None, :]) - dy * np.sin(phi[None, None, :])
    B = dx**2 + dy**2
    Cx = -np.cos(phi[None, None, :])
    Cy = -np.sin(phi[None, None, :])
    Dx = dx
    Dy = dy
    E = np.sqrt(np.maximum(B - A**2, 1e-12))  # avoid sqrt of negative

    numerator = s[None, None, :]**2 + 2*A*s[None, None, :] + B
    safe_ratio = np.maximum(numerator / B, 1e-12)
    log_term = np.log(safe_ratio)
    atan_term = np.arctan2(s[None, None, :] + A, E) - np.arctan2(A, E)

    Mx = 0.5 * Cx * log_term + ((Dx - A * Cx) / E) * atan_term
    My = 0.5 * Cy * log_term + ((Dy - A * Cy) / E) * atan_term

    lam = source_strengths.flatten()
    U = np.sum(lam[None, None, :] * Mx / (2*np.pi), axis=2)
    V = np.sum(lam[None, None, :] * My / (2*np.pi), axis=2)

    U += V_fs * np.cos(V_a) #add the freestream velocity
    V += V_fs * np.sin(V_a)

    # checking if the points are inside or on the boundary fo the airfoil
    verts = np.column_stack((XB, YB))
    airfoil_path = Path(verts) #vertices of the airfoil path
    points = np.column_stack((XXX.ravel(), YYY.ravel())) 
    inside = airfoil_path.contains_points(points) #1d array
    inside = inside.reshape(XXX.shape)
    tol = 0.01  # 1% of chord
    near_surface = airfoil_path.contains_points(points, radius=-tol)
    near_surface = near_surface.reshape(XXX.shape)
    mask = inside | near_surface # vectorised
    U[mask] = np.nan
    V[mask] = np.nan
    speeds = np.sqrt(U**2 + V**2)

    speed_flat = speeds.ravel()
    x_fine = np.linspace(XXX.min(), XXX.max(), 600)
    y_fine = np.linspace(YYY.min(), YYY.max(), 300)
    X_fine, Y_fine = np.meshgrid(x_fine, y_fine)

    valid = (~inside.ravel()) & (~np.isnan(speed_flat))

    speed_fine = griddata(points[valid], speed_flat[valid], (X_fine, Y_fine), method='cubic')

    #VELOCITY DISTRIBUTION PLOT
    fig, ax1 = plt.subplots(figsize=(12, 4))

    naca_plot(nacadigits)

    # im = ax1.imshow(
    #     speed_fine,
    #     extent=[XXX.min(), XXX.max(), YYY.min(), YYY.max()],
    #     origin="lower",
    #     cmap="turbo",
    #     interpolation="bilinear",
    #     aspect="equal"
    # )

    plt.streamplot(XXX, YYY, U, V)
    #plt.quiver(XXX, YYY, U, V, headwidth=0.5)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis('equal')
    #plt.grid(True)
    plt.suptitle(f"NACA {nacadigits} Airfoil - Velocity distribution", fontsize=13)
    plt.title(f"Angle of attack: {V_a} | Freestream velocity: {V_fs}", fontsize=10)
    plt.show()

    #PRESSURE DISTRIBUTION PLOT
    rho = 1.225      
    P_inf = 0        

    P = P_inf + 0.5 * rho * (V_fs**2 - speed_fine**2)
    Cp = 1 - (speed_fine / V_fs)**2
    fig, ax = plt.subplots(figsize=(12,4))

    cmap = plt.cm.turbo

    #center the colormap at 0
    norm = TwoSlopeNorm(vmin=np.min(Cp), vcenter=0, vmax=np.max(Cp))

    im = ax.imshow(
        Cp,
        extent=[XXX.min(), XXX.max(), YYY.min(), YYY.max()],
        origin="lower",
        cmap=cmap,
        norm=norm,       
        interpolation="bilinear",
        aspect="equal"
    )
    plt.suptitle(f"NACA {nacadigits} Airfoil - Pressure distribution", fontsize=13)
    plt.title(f"Angle of attack: {V_a} | Freestream velocity: {V_fs}", fontsize=10)

    plt.colorbar(im, label='Pressure Coefficient')
    naca_plot(nacadigits)
    plt.axis('equal')
    plt.show()

    #plot cp instead

    
def naca_plot (digits):
    #plt.figure(figsize=(10, 4))
    xu, xl, yu, yl = naca(digits)
    x_polygon = np.concatenate([xu, xl[::-1]])  # go along upper, then along lower
    y_polygon = np.concatenate([yu, yl[::-1]])

    plt.fill(x_polygon, y_polygon, color=(1, 1, 1))
    plt.plot(xu, yu, label='Upper surface', linewidth=1, color='black')
    plt.plot(xl, yl, label='Lower surface', linewidth=1, color='black')
    # plt.axis('equal')
    # plt.show()


plotsourcepanel("0412", V_fs = 1000, V_a = 0.2)

#naca_plot("5412")