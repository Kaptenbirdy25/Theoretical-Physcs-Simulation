# -*- coding: utf-8 -*-
"""
Split Operator Method for simulating the time dependent Schrodinger equation
with real time animation

The code solves the time dependent SE, animates the solution, 
and stores the final frame in the file plot.png
The initial state is here a Gaussian wave packet.
Any potential can be investigated.

MW version 250402 
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import animation
from scipy.fftpack import fft,ifft,fftshift      # fast Fourier transforms

T_values = []
R_values = []
start = 0.1
end = 1

a = 1/start**0.5
b = 1/end**0.5
n = 19
#E_values = [0.1*i for i in range(1,11)]
E_values = [(a+(b-a)*(j/n))**(-2) for j in range(n+1)]


for E in E_values:
    # set x-axis scale
    N = 2**13    # choice suitable for fft
    dx = 0.1
    L = N*dx
    x = dx*(np.arange(N)-0.5*N)

    # set momentum scale
    dk = 2*np.pi/L
    k = -N*dk/2 + dk*np.arange(N)

    # time parameters  
    t = 0.0                         # start time
    dt = 0.01                       # time step
    tmax = 1000.                    # max time
    nsteps = 50                    # number of time steps between frame updates
    frames = int(tmax/(nsteps*dt))

    # parameters for potential barrier
    w = 2.0                         # width of potential
    V0 = 1.0                        # height of potential

    # quantum parameters
    hbar = 1.0
    p = hbar*k 
    m = 1.0

    # parameters for the initial gaussian wave packet
    a = 8.0                         # width of gaussian
    x0 = -100.0                     # initial center position
    #E = 1                         # energy
    k0 = np.sqrt(2*m*E)/hbar        # wavevector of wavepacket motion
    print('k0,E=',k0,E) 

    ######################################################################
    # Gaussian wave packet of width a, centered at x0, with momentum k0 
    def gaussian(x, a, x0, k0):
        return ((a*np.sqrt(np.pi))**(-0.5)
                * np.exp(-0.5*((x-x0)*1./a)**2 + 1j*x*k0))
    ######################################################################
    # Free Gaussian wave packet of width a, centered at x0, with momentum k0
    # at time t
    def exactgaussian(x, a, x0, k0, t):
        gamma = np.sqrt(1+1j*t/(m*a**2))
        return ((1./(a**2*np.pi))**0.25/gamma*np.exp(-(x-x0-k0*t/m)**2/
        (2.*a**2*gamma**2)+1j*k0*(x-x0-k0*t/2./m)))
    ######################################################################
    def theta(x):    # Heaviside function
        x = np.asarray(x)
        y = np.zeros(x.shape)
        y[x > 0] = 1.0
        return y
    ######################################################################
    def potential(x):   # potential that can be selected to be any function
        pot = 0*x        # free particle
        #pot[x > 0] = 100. # potential wall 
        #pot = V0*theta(x)  # potential step
        #pot = V0*(theta(x+w/2.0)-theta(x-w/2.0))  # square barrier
        pot = V0*theta(x-1)/(x+1.e-10)  # Gamow Coulomb barrier
        return pot      
    ######################################################################

    # Define arrays of potential energy and time evolution operators
    pot = potential(x)     # potential energy
    expV_half = np.exp(-1j*pot*dt/2/hbar)           # time evolution from potential energy
    expV = expV_half*expV_half                   # time evolution from potential energy
    expT = fftshift(np.exp(-1j*p*p*dt/(2*m)/hbar))  # time evolution from kinetic energy
    # (fftshift stores the momenta in normal order, see the scipy documentation)

    # calculate initial wave function
    psi = gaussian(x,a,x0,k0)                    # initial wave packet
    psix=exactgaussian(x,a,x0,k0,t)
    #psix=exactgaussian(x,a,x0,k0,t)-exactgaussian(x,a,-x0,-k0,t) # mirror image

    # set up the figure and the plot element to animate
    fig = plt.figure(figsize=(12,8),dpi=80)
    plt.xlim(-100,100)
    plt.ylim(0,0.1)
    plt.xlabel('x', fontsize=15)
    plt.ylabel('$|\Psi(x,t)|^2$', fontsize=15)
    psi2_curve, = plt.plot([], [], c='b', lw=4)
    psix2_curve, = plt.plot([], [], c='r', linestyle='dashed', lw=4)
    # plot potential
    potential_curve, = plt.plot(x, 0.05*pot, c='black', lw=6) 

    # calculations
    def step():
        global psi,psix,t
        for it in range(nsteps) :              # don't plot all steps to speed up animation
            psi = ifft(expT*fft(expV*psi))     # one time step
        t += nsteps*dt
        psix=exactgaussian(x,a,x0,k0,t)
        #psix=exactgaussian(x,a,x0,k0,t)-exactgaussian(x,a,-x0,-k0,t) # mirror image
        #print(t)
                                                                                                                    
    # initialization function: plot the background of each frame
    def init():
        psi2_curve.set_data([], [])
        psix2_curve.set_data([], [])
        return psi2_curve, psix2_curve 

    # animation function called sequentially
    def animate(i):
        step() 
        psi2_curve.set_data(x, abs(psi)**2)
        psix2_curve.set_data(x, abs(psix)**2)
        return psi2_curve, psix2_curve 

    # call the animator.  blit=True means only re-draw the parts that have changed.
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                frames=frames, interval=10, repeat=False)
    plt.show()

    # Save final frame
    #fig = plt.figure(figsize=(12,8),dpi=80)
    #plt.xlim(-100,100)
    #plt.ylim(0,0.1)
    #plt.plot(x, abs(psi)**2, c='b', lw=4)
    #plt.plot(x, abs(psix)**2, c='r', linestyle='dashed', lw=4)
    #plt.plot(x, 0.05*pot, c='black', lw=6) 
    #plt.savefig('./fig.pdf', bbox_inches='tight')
    #plt.show()

    # calculate T and R for final state
    T=np.sum(abs(psi[N//2:N])**2)
    R=np.sum(abs(psi[0:N//2])**2)
    # normalize to T+R=1
    A=T+R
    T/=A
    R/=A
    #print('T,R=',T,R)
    T_values.append(T)
    R_values.append(R)



print("T värden:",T_values)
print("R-värden:",R_values)
print("E-värden:",E_values)

# T vs E plot
plt.plot(E_values, T_values, 'r^', label = 'Transmissionskoeff. T')
plt.xlabel('E')
plt.ylabel('T')
plt.legend()
plt.title('Transmissionskoefficienten T som funktion av E')
plt.show()

# ln T vs 1/sqrt(E) plot
inv_sqrt_E = [1/np.sqrt(E) for E in E_values]
log_T = [np.log(T) for T in T_values[:(n+1)//2]]
(alpha, beta) = np.polyfit(inv_sqrt_E[:(n+1)//2], log_T, 1)
T_theory = [np.exp(beta + alpha*E) for E in inv_sqrt_E]
"""
T1 = T_values[0]
T2 = T_values[1]
T_theory = [T1*(T1/T2)**((inv_sqrt_E[0] - Ecurr)/(inv_sqrt_E[1] -inv_sqrt_E[0])) for Ecurr in inv_sqrt_E]"""
plt.plot(inv_sqrt_E, T_values, 'r^', label = 'Uppmätt T')
plt.plot(inv_sqrt_E, T_theory, 'b-', label = 'Teoretisk T')
#plt.yscale('log', basey=np.e)
plt.yscale('log')
x_label = r'1/$\sqrt{E}$'
plt.xlabel(x_label)
plt.ylabel('log(T)')
plt.legend()
title = r'Logaritmen av T som funktion av 1/$\sqrt{E}$ teori vs uppmätt'
plt.title(title)
plt.show()

# First run
"""
T värden: [0.002484754793449419, 0.041885147618123515, 0.1652753753888648, 0.34618913566957915, 0.5220783421481272, 0.6591748300703985, 0.7554407320279989, 0.8206987406048217, 0.8650134994190926, 0.8956772147826096]
R-värden: [0.9975152452065505, 0.9581148523818764, 0.8347246246111352, 0.6538108643304209, 0.4779216578518729, 0.3408251699296016, 0.2445592679720011, 0.17930125939517835, 0.13498650058090733, 0.10432278521739029]
E-värden: [0.1, 0.2, 0.30000000000000004, 0.4, 0.5, 0.6000000000000001, 0.7000000000000001, 0.8, 0.9, 1.0]

"""

"""
Att göra:
 - Fler datapunkter för E<0.5
 - Linje för teori i graf 2
 - Fixa bas till e i y-axeln för figur 2
"""
""" 2:nd run
T värden: [0.0024832069774301936, 0.0033304303250959373, 0.005387773255811206, 0.006195622798830547, 0.00856725146028279, 0.011949388128319674, 0.01681598157948267, 0.02387998053382505, 0.034122974377693495, 0.049026144220250444, 0.07059789856552157, 0.10161609625142753, 0.14547724895543915, 0.20589754024407164, 0.28589161823015374, 0.38592501544545094, 0.5016578554342204, 0.6228424660153798, 0.7356177672093112, 0.8281603167093933, 0.8956771971263866]
R-värden: [0.9975167930225699, 0.996669569674904, 0.9946122267441888, 0.9938043772011694, 0.9914327485397172, 0.9880506118716804, 0.9831840184205173, 0.976120019466175, 0.9658770256223065, 0.9509738557797495, 0.9294021014344784, 0.8983839037485725, 0.8545227510445609, 0.7941024597559283, 0.7141083817698463, 0.6140749845545491, 0.4983421445657795, 0.3771575339846201, 0.2643822327906888, 0.1718396832906067, 0.10432280287361338]
E-värden: [0.10000000000000002, 0.10720507769440969, 0.1152178599710258, 0.12416374471111229, 0.13419344440355702, 0.1454893756626481, 0.15827401259197882, 0.17282092537313834, 0.18946953785147194, 0.20864510816352552, 0.23088615702040702, 0.25688269386579565, 0.2875303870442104, 0.3240087570941857, 0.3678963874436686, 0.4213446238355842, 0.48734633239789266, 0.5701641742665621, 0.676036542689331, 0.8143877043647422, 1.0]
"""


""" 3rd run
T värden: [0.0024845219847444955, 0.00338704805911038, 0.004684377355592053, 0.006503856673369536, 0.009170600990793944, 0.013059911971706823, 0.018771177979283685, 0.02722627069422879, 0.039723787221721395, 0.058268864285611024, 0.08556845936131512, 0.1252394341490766, 0.18148624301349225, 0.25841640727943027, 0.3577965352300331, 0.47640924635937165, 0.6039015498036441, 0.7245417534575631, 0.8239063576549759, 0.8956771981097604]
R-värden: [0.9975154780152555, 0.9966129519408896, 0.995315622644408, 0.9934961433266305, 0.990829399009206, 0.9869400880282931, 0.9812288220207164, 0.9727737293057712, 0.9602762127782787, 0.9417311357143889, 0.9144315406386849, 0.8747605658509234, 0.8185137569865077, 0.7415835927205697, 0.6422034647699669, 0.5235907536406283, 0.396098450196356, 0.2754582465424369, 0.1760936423450241, 0.10432280189023962]
E-värden: [0.10000000000000002, 0.1076056638302477, 0.11611320355997132, 0.12567105841449172, 0.13645951269937978, 0.14869926007520654, 0.1626627805261795, 0.1786896374847384, 0.19720731840892966, 0.2187600394077618, 0.2440491919108485, 0.2739911367404408, 0.30980140053216054, 0.35312001562340817, 0.4062026937894748, 0.4722205352676468, 0.5557448617072378, 0.6635603941579431, 0.8060878689647829, 1.0]
"""