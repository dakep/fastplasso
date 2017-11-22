#' (Post-)LASSO Estimates of Regression
#'
#' Estimate the LASSO and Post-LASSO (PLASSO) regression coefficients.
#'
#' This solves the minimization problem
#' \deqn{\frac{1}{2 N} RSS + \lambda \left(
#'         \frac{(1 - \alpha)} {2} \| \beta \|_2^2 + \alpha \| \beta \|_1
#'  \right)}{
#'      (1/2N) RSS + \lambda * (
#'          (1 - \alpha) / 2 * L2(\beta)^2 + \alpha * L1(\beta)
#'  )}
#'
#'
#' @param x data matrix with predictors
#' @param y response vector
#' @param keep what steps (i.e., nr. of active variables) to keep. If missing or \code{NULL} and
#'      \code{lambda} is also missing or \code{NULL}, all steps are kept.
#' @param lambda what steps (in terms of the regularization parameter lambda) to keep.
#'      If missing or \code{NULL} and \code{lambda} is also missing or \code{NULL}, all steps
#'      are kept.
#' @param intercept should an intercept be estimated?
#' @param eps numeric tolerance level. Any (absolute) value smaller than this is
#'      effectively 0.
#' @param use_gram use a precomputed Gram matrix (if \code{TRUE}) or not (\code{FALSE}).
#'      By default this depends on the size of the problem. For small to medium problems
#'      precomputing the Gram matrix is significantly faster. For large problems,
#'      the possible speed gains are lost due to the large size of the Gram matrix.
#' @return
#'  \item{lambda}{vector of lambda values.}
#'  \item{lasso_coefficients}{matrix of LASSO regression coefficients. Each
#'      column corresponds to the estimate for the lambda value at the same
#'      index.}
#'  \item{plasso_coefficients}{matrix of PLASSO regression coefficients. Each
#'      column corresponds to the estimate for the lambda value at the same
#'      index.}
#'
#' @importFrom Rcpp evalCpp
#' @useDynLib fastplasso, .registration = TRUE
#' @export
fastplasso <- function(x, y, keep, lambda, intercept = TRUE, eps = 1e-12, use_gram) {
    opts <- list(
        eps = as.numeric(eps)[1L],
        use_gram = TRUE
    )

    y <- drop(y)

    dX <- dim(x)
    dY <- dim(y)
    yl <- length(y)

    if (is.null(yl) || (!is.null(dY) && length(dY) != 1L) || !is.numeric(y)) {
        stop("`y` must be a numeric vector")
    }

    if (is.null(dX) || length(dX) != 2L || !is.numeric(x) || dX[1L] != yl) {
        stop("`x` must be a numeric matrix with the same number of ",
             "observations as `y`")
    }

    if (anyNA(x) || anyNA(y)) {
        stop("Missing values are not supported")
    }

    if (missing(use_gram)) {
        opts$use_gram <- (dX[2L] <= 1500L)
    } else {
        opts$use_gram <- isTRUE(use_gram)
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

    plassores <- .Call(
        C_fastplasso,
        x,
        y,
        intercept,
        keep,
        lambda,
        opts
    )

    plassores$has_intercept <- intercept

    class(plassores) <- "fastplasso"

    return(plassores)
}

#' Cross-validate (Post-)LASSO
#'
#' Perform k-fold cross-validation for \code{\link{fastplasso}}.
#'
#' @param x data matrix with predictors
#' @param y response vector
#' @param cv_k number of cross validation folds.
#' @param cv_measure function (name) which takes a matrix of residuals and
#'      returns a performance measure for each column.
#' @param ... additional arguments passed on to \code{\link{fastplasso}}.
#' @return
#'  \item{lambda}{vector of lambda values.}
#'  \item{lasso_coefficients}{matrix of LASSO regression coefficients. Each
#'      column corresponds to the estimate for the lambda value at the same
#'      index.}
#'  \item{plasso_coefficients}{matrix of PLASSO regression coefficients. Each
#'      column corresponds to the estimate for the lambda value at the same
#'      index.}
#'  \item{cvres}{data frame with lambda, average cross-validated performance
#'      and the estimated standard deviation.}
#'
#' @useDynLib fastplasso, .registration = TRUE
.fastplasso_cv <- function(x, y, cv_k = 10, cv_measure, ...) {
    y <- drop(y)

    dX <- dim(x)
    dY <- dim(y)
    yl <- length(y)

    if (is.null(yl) || (!is.null(dY) && length(dY) != 1L) || !is.numeric(y)) {
        stop("`y` must be a numeric vector")
    }

    if (is.null(dX) || length(dX) != 2L || !is.numeric(X) || dX[1L] != yl) {
        stop("`X` must be a numeric matrix with the same number of ",
             "observations as `y`")
    }

    if (anyNA(x) || anyNA(y)) {
        stop("Missing values are not supported")
    }

    # Define CV segments randomly
    cv_k <- as.integer(cv_k)[1L]
    cv_segments <- c(
        list(full = integer(0L)),
        split(seq_along(y), sample(rep_len(seq_len(cv_k), yl)))
    )

    if (missing(cv_measure)) {
        cv_measure <- function(resids) {
            sqrt(colMeans(resids^2))
        }
    } else {
        cv_measure <- match.fun(cv_measure)
    }

    ## Worker CV function.
    ## Requires the following variables in the environment:
    ## x, y, cv_measure
    elnet_job_cv <- function(cv_ind, ...) {
        if (length(cv_ind) > 0L) {
            X_test <- x[cv_ind, , drop = FALSE]
            y_test <- y[cv_ind]
            X_train <- x[-cv_ind, , drop = FALSE]
            y_train <- y[-cv_ind]
        } else {
            X_test <- NULL
            y_test <- NULL
            X_train <- x
            y_train <- y
        }

        cv_fold_res <- fastplasso(
            X_train,
            y_train,
            ...
        )

        if (length(cv_ind) > 0L) {
            # Only return the performance measures
            # `predictions` are ordered from smallest to largest lambda
            return(list(
                lasso = cv_measure(y_test - cbind(1, X_test) %*% cv_fold_res$lasso_coefficients),
                plasso = cv_measure(y_test - cbind(1, X_test) %*% cv_fold_res$plasso_coefficients)
            ))
        } else {
            # Return the full result
            return(cv_fold_res)
        }
    }

    cv_results <- lapply(
        cv_segments,
        elnet_job_cv,
        ...
    )

    # Merge the full result into the return structure
    ret_struct <- list()

    for (ri in names(cv_results$full)) {
        ret_struct[[ri]] <- cv_results$full[[ri]]
    }

    # Add the CV results
    cv_results_lasso <- matrix(
        unlist(lapply(cv_results[-1L], '[[', 'lasso')),
        ncol = cv_k
    )

    cv_results_plasso <- matrix(
        unlist(lapply(cv_results[-1L], '[[', 'plasso')),
        ncol = cv_k
    )

    ret_struct$cvres <- data.frame(
        lambda = ret_struct$lambda_seq,
        lasso_cvavg = rowMeans(cv_results_lasso),
        lasso_cvsd = apply(cv_results_lasso, 1, sd),
        plasso_cvavg = rowMeans(cv_results_plasso),
        plasso_cvsd = apply(cv_results_plasso, 1, sd)
    )

    return(ret_struct)
}
