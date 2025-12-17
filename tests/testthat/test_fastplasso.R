library(fastplasso)
library(testthat)

## Gradient of the LS-EN objective function
##
## (1/2n) sum(weights * residuals^2) +
##   + lambda * (0.5 * (1 - alpha) * sum(beta^2) + alpha * penalty_loadings * abs(beta))
##
grad_en <- function (est, x, y, intercept = TRUE, lambda = est$lambda) {
  # Loss + L2
  resid <- drop(y - x %*% est$beta - est$intercept)
  grad_beta <- -drop(resid %*% x) / length(y)
  grad <- if (intercept) {
    c(-mean(resid), grad_beta)
  } else {
    grad_beta
  }

  nnz_betas <- as.vector(abs(est$beta) > 0)
  if (!is.logical(nnz_betas)) {
    fail("Cannot determine indices of non-zero coefficient")
    return(0)
  }

  nzind <- intercept + which(nnz_betas)
  zind <- intercept + which(abs(est$beta) == 0)
  if (length(nzind) > 0L) {
    grad[nzind] <- grad[nzind] + lambda * sign(est$beta[nzind - intercept])
  }
  grad[zind] <- ifelse(grad[zind] < -lambda,
                       grad[zind] + lambda,
                       ifelse(grad[zind] > lambda,
                              grad[zind] - lambda,
                              0))
  return(grad)
}

check_with_lambda <- function (nobs, xdim, num_tol, num_tol_comp = num_tol) {
  set.seed(123)
  x <- matrix(rnorm(nobs * xdim), ncol = xdim)
  y <- 6 + rowSums(x[ , 1:min(xdim, 3), drop = FALSE]) + rnorm(nrow(x))
  lambda <- c(0.8, 0.4, 0.1, 0.01, 0.001, 0.0001)

  max_gradient <- \ (intercept) {
    intercept <- !grepl('w/o', intercept, fixed = TRUE)
    ests <- fastplasso(x, y, lambda = lambda, intercept = intercept, eps = num_tol)

    max(sapply(ests$lasso, \(est) {
      sum(grad_en(est, x = x, y = y, intercept = intercept)^2)
    }))
  }

  invisible(lapply(c('w/o intercept', 'w/ intercept'), \(intercept) {
    expect_lte(max_gradient(!!intercept), !!num_tol_comp)
  }))
}

check_with_nkeep <- function (nobs, xdim) {
  set.seed(123)
  x <- matrix(rnorm(nobs * xdim), ncol = xdim)
  y <- 6 + rowSums(x[ , 1:min(xdim, 3), drop = FALSE]) + rnorm(nrow(x))

  invisible(lapply(c(FALSE, TRUE), \(intercept) {
    nkeep <- seq_len(min(nobs - as.integer(intercept), xdim))
    ests <- fastplasso(x, y, keep = nkeep, intercept = intercept)

    kept <- vapply(ests$plasso, FUN.VALUE = integer(1), FUN = \(est) {
      length(est$beta@i)
    })
    expect_setequal(kept, nkeep)
  }))
}


for (nobs in c(10, 100, 1000)) {
  for (xdim in c(2, 3, 10, 100)) {
    test_name <- sprintf("Fastplasso with n=%d, p=%d", nobs, xdim)
    test_that(test_name, {
      check_with_lambda(nobs = nobs, xdim = xdim, num_tol = 1e-12)
      check_with_nkeep(nobs = nobs, xdim = xdim)
    })
  }
}
