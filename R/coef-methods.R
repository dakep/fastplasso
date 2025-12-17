#' Extract Model Coefficients
#'
#' @param object a fastplasso estimate to extract coefficients from.
#' @param s the number of variables in the model (for `what="plasso"`) or the value of the
#'    penalty parameter (for `what="lasso"`).
#' @param sparse return a sparse vector or a dense (base R) numeric vector
#' @param what Whether `s` refers to the number of non-zero coefficients (`plasso`) or
#'   the penalization strength (`lasso`).
#' @param ... currently not used.
#' @return if `sparse = FALSE` a numeric vector of size \eqn{p + 1}.
#'    Otherwise a sparse vector.
#'
#' @importFrom Matrix drop
#' @importClassesFrom Matrix dsparseVector
#'
#' @export
coef.fastplasso <- function(object, s, what = c("plasso", "lasso"), sparse = TRUE, ...) {
  what <- match.arg(what)

  res <- switch(what, plasso = .plasso_coefs(object, s), lasso = .lasso_coefs(object, s))

  if (!isTRUE(sparse)) {
    return(as.numeric(res))
  }

  return(res)
}

.plasso_coefs <- function(object, nkeep) {
  nvars <- sapply(object$plasso, \(x) length(x$beta@i) )
  unlist(lapply(nkeep, function (nk) {
    ret_ind <- match(nk, nvars)
    if (length(ret_ind) == 0L || anyNA(ret_ind)) {
      warning(sprintf("requested number of variables (%d) not available", nk))
      return(list())
    }

    object$plasso[ret_ind]
  }), recursive = FALSE, use.names = FALSE)
}


.lasso_coefs <- function(object, lambda) {
  lambda_seq <- unlist(lapply(object$lasso, `[[`, 'lambda'))
  if (length(lambda_seq) == 0L) {
    stop("No LASSO solutions computed.")
  }
  lapply(lambda, \(l) {
    if (l >= max(lambda_seq)) {
      return(object$lasso[[length(object$lasso)]])
    } else if (l <= min(lambda_seq)) {
      return(object$lasso[[1L]])
    }

    upper_lambda_ind <- min(which(l <= lambda_seq))
    lower_lambda_ind <- max(which(l >= lambda_seq))

    if (upper_lambda_ind == lower_lambda_ind) {
      return(object$lasso[[upper_lambda_ind]])
    }

    interp_beta <- ((l - lambda_seq[[lower_lambda_ind]]) * object$lasso[[upper_lambda_ind]]$beta +
      (lambda_seq[[upper_lambda_ind]] - l) * object$lasso[[lower_lambda_ind]]$beta) /
        (lambda_seq[[upper_lambda_ind]] - lambda_seq[[lower_lambda_ind]])
    interp_int <- ((l - lambda_seq[[lower_lambda_ind]]) * object$lasso[[upper_lambda_ind]]$intercept +
      (lambda_seq[[upper_lambda_ind]] - l) * object$lasso[[lower_lambda_ind]]$intercept) /
        (lambda_seq[[upper_lambda_ind]] - lambda_seq[[lower_lambda_ind]])

    list(intercept = interp_int, beta = interp_beta, lambda = l)
  })
}

