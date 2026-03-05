import numpy as np
import matplotlib.pyplot as plt

    # Python simulation of an electron in a 1d infinite box potential
    # Integrate time independent SE using the Verlet method
    # Locate eigenvalues by the shooting method
    # MW 250402
def verlet(N):

    hbar=1.0545718e-34 # Plancks constant
    h=6.62607015e-34   # Plancks constant
    m=9.10938356e-31   # electron mass
    e=1.60217662e-19   # electron charge=-e

    #N=10              # number of mesh points
    a=1.0e-9           # well width a=1 nm
    dx=a/N             # step length
    dx2=dx**2          # step length squared
    c=2.0*m/hbar**2    # constant in Schrödinger equation

    # exact solution for infinite box potential
    E=h**2/(8*m*a**2)  # Joule
    EeV=E/e            # electron volt
    #print('E1=',EeV,'eV')
    #print('E2=',EeV*2**2,'eV')

    # input energy guess
    #EeV = 0.3760          # input energy in eV: test 0.3 , 0.4 , 0.3760 , 1.5
    #E = EeV*e          # input energy in J

    # potential energy function
    def V(x):
        y = 0.0
        #y = x**2/2 # harmonic oscillator
        #y = x**2/2 + x**4 # anharmonic oscillator
        return y

    # initial values and lists
    x = 0               # initial value of position x

    # even solution
    #psi = 1.0           # wave function at initial position
    #dpsi = 0.0          # derivative of wave function at initial position

    # odd solution
    psi = 0.0           # wave function at initial position
    dpsi = 1.0          # derivative of wave function at initial position

    x_tab = []          # list to store positions for plot
    psi_tab = []        # list to store wave function for plot
    x_tab.append(x/a)
    psi_tab.append(psi)

    for i in range(N) :
        d2psi = c*(V(x)-E)*psi
        psi += dpsi*dx + 0.5*d2psi*dx2
        d2psinew = c*(V(x+dx)-E)*psi
        dpsi += 0.5*(d2psi+d2psinew)*dx
        x += dx
        x_tab.append(x/a)
        psi_tab.append(psi)

    return psi
    #print('E=',EeV,'eV , psi(x=a)=',psi)


print(verlet(10))

N_list = [int(10**(j/3)) for j in range(3,20)]
error_list = [abs(verlet(N)) for N in N_list]

theoretical_error = [(1/N**2)*10**(-9.38) for N in N_list]

print(N_list)
print(error_list)

plt.plot(N_list, theoretical_error, color='orange', label = 'Teoretisk fel i $|\psi(x=a)|$')
plt.scatter(N_list, error_list, marker = 'o', label = 'Uppmätt fel i $|\psi(x=a)|$')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('log N')
plt.ylabel('log fel')
plt.legend()
plt.title('Uppmätt och teoretisk integrationsfel i $|\psi(x=a)|$ för olika N')
plt.show()

