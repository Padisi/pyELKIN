import numpy as np
import cupy as cp
from typing import Optional
from cupyx.scipy.sparse.linalg import gmres, LinearOperator

def inverseMdot(
    v: cp.ndarray,
    mdot: callable,
    x0: Optional[cp.ndarray] = None,
    callback: Optional[callable] = None,
    atol: Optional[float] = 0,
    rtol: Optional[float] = 1e-6,
) -> cp.ndarray:
    '''
    Solves the linear system Ax = v for x, where A is a linear operator defined by the function mdot.
    Parameters:
    v: The right-hand side vector.
    mdot: A function that takes a vector x and returns the result of the linear operator A applied to x (i.e., A @ x).
    x0: An optional initial guess for the solution. If not provided, it defaults to None, which means that the solver will use a default initial guess (usually a zero vector).
    callback: An optional function that is called after each iteration of the solver. It takes the current solution vector as an argument and can be used for monitoring convergence or logging.
    atol: An optional absolute tolerance for convergence. The solver will consider the solution to have converged when the norm of the residual (the difference between the left-hand side and right-hand side of the system) is less than atol.
    rtol: An optional relative tolerance for convergence. The solver will consider the solution to have converged when the norm of the residual is less than rtol times the norm of the right-hand side vector.
    '''
    n = v.shape
    n1 = n[0]
    op = LinearOperator((n1, n1), matvec=mdot)
    x, exitCode = gmres(op, v, x0=x0, callback=callback, atol=atol, rtol=rtol)
    if exitCode != 0:
        string = ""
        string += "GMRES failed, info =" + str(exitCode) + "\n"
        string += "v = " + str(v) + "\n"
        string += "x = " + str(x) + "\n"
        string += "Ax = " + str(mdot(x)) + "\n"
        string += "residual = " + str(mdot(x) - v) + "\n"
        raise ValueError(string)
    return x
