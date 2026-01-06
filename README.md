# Source Panel Method In Python
A 2D airflow analyser to visualise flows over NACA airfoils.

![Velocity Lines](velocitylines.png)
![Pressure Distribution](pressuredistribution.png)

## Overview
The program simulates inviscid, incompressible, and irrotational flow around the airfoil using the source panel method and visualises the resulting velocity and pressure distributions. The program produces a grid of points around the airfoil where the velocity and pressure fields are computed. I visualise the flow using quiver plots, colour maps and streamline plots. The pressure coefficients at each point in the grid are calculated through Bernoulli’s equation and the freestream velocity.

## Dependencies
Python 3.x with matplotlib and scipy.
See requirements.txt for a file produced by `pip freeze`.