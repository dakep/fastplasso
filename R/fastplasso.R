#' (Post-)LASSO Estimates of Regression
#'
#' Estimate the LASSO and Post-LASSO (PLASSO) regression coefficients.
#'
#' This solves the minimization problem
#' \deqn{\frac{1}{2 N} RSS + \lambda \| \beta \|_1}{
#'    (1/2N) RSS + \lambda * || \beta ||_1
#'  }
#'
#'
#' @param x data matrix with predictors
#' @param y response vector
#' @param keep what steps (i.e., nr. of active variables) to keep. If missing or \code{NULL} and
#'    \code{lambda} is also missing or \code{NULL}, all steps are kept.
#' @param lambda what steps (in terms of the regularization parameter lambda) to keep.
#'    If missing or \code{NULL} and \code{lambda} is also missing or \code{NULL}, all steps
#'    are kept.
#' @param intercept should an intercept be estimated?
#' @param eps,use_gram deprecated and ignored.
#' @return
#'  \item{lambda}{vector of lambda values.}
#'  \item{lasso}{list of LASSO regression coefficients.}
#'  \item{plasso_coefficients}{list of PLASSO regression coefficients.}
#'
#' @importFrom Rcpp evalCpp
#' @useDynLib fastplasso, .registration = TRUE
#' @export
fastplasso <- function(x, y, keep, lambda, intercept = TRUE, eps, use_gram) {
  y <- drop(y)
  dX <- dim(x)
  dY <- dim(y)
  yl <- length(y)

  if (is.null(yl) || (!is.null(dY) && length(dY) != 1L) || !is.numeric(y)) {
    stop("`y` must be a numeric vector")
  }

  if (is.null(dX) || length(dX) != 2L || !is.numeric(x) || dX[1L] != yl) {
    stop("`x` must be a numeric matrix with the same number of observations as `y`")
  }

  if (anyNA(x) || anyNA(y)) {
    stop("Missing values are not supported")
  }

  if (missing(keep)) {
    keep <- integer(0L)
  } else if (is.null(keep)) {
    keep <- integer(0L)
  }

  if (missing(lambda)) {
    lambda <- numeric(0L)
  } else if (is.null(lambda)) {
    lambda <- numeric(0L)
  }

  keep <- sort(as.integer(keep))
  lambda <- sort(as.numeric(lambda), decreasing = TRUE)

  plassores <- .Call(C_fastplasso, x, y, intercept, keep, lambda)

  plassores$has_intercept <- intercept

  class(plassores) <- 'fastplasso'

  return(plassores)
}
