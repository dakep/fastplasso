#' Extract Model Coefficients
#'
#' @param object a fastplasso estimate to extract coefficients from.
#' @param s the number of variables in the model (for \code{what="plasso"}) or the value of the
#'      penalty parameter (for \code{what="lasso"}).
#' @param sparse return a sparse vector or a dense (base R) numeric vector
#' @param correction should a correction factor be applied to the EN estimate?
#'       See \code{\link{elnet}} for details on the applied correction.
#' @param ... currently not used.
#' @return if \code{sparse = FALSE} a numeric vector of size \eqn{p + 1}.
#'      Otherwise a sparse matrix with one column and \eqn{p + 1} rows.
#'
#' @importFrom Matrix drop
#' @importClassesFrom Matrix dgCMatrix
#'
#'
#' @export
coef.fastplasso <- function(object, s, what = c("plasso", "lasso"), sparse = TRUE, ...) {
    what <- match.arg(what)

    res <- switch(
        what,
        plasso = .plasso_coefs(object, s),
        lasso = .lasso_coefs(object, s)
    )

    if (!isTRUE(sparse)) {
        return(drop(as.matrix(res)))
    }

    return(res)
}

.plasso_coefs <- function(object, nkeep) {
    nvars <- diff(object$plasso_coefficients@p) - object$has_intercept
    ret_cols <- match(nkeep, nvars)
    if (length(ret_cols) == 0L || anyNA(ret_cols)) {
        warning("requested nr. of variables not available")
        return(numeric(0L))
    }
    return(object$plasso_coefficients[ , ret_cols, drop = FALSE])
}


.lasso_coefs <- function(object, lambda) {
    lambda_res <- lapply(lambda, function (l) {
        if (l >= max(object$lambda_seq)) {
            return(object$lasso_coefficients[ , ncol(object$lasso_coefficients), drop = FALSE])
        } else if (l <= min(object$lambda_seq)) {
            return(object$lasso_coefficients[ , 1L, drop = FALSE])
        }

        upper_lambda_ind <- min(which(l <= object$lambda_seq))
        lower_lambda_ind <- max(which(l >= object$lambda_seq))

        interp_coef <- ((l - object$lambda_seq[lower_lambda_ind]) * object$lasso_coefficients[ , upper_lambda_ind, drop = FALSE] +
            (object$lambda_seq[upper_lambda_ind] - l) * object$lasso_coefficients[ , lower_lambda_ind, drop = FALSE]) /
                (object$lambda_seq[upper_lambda_ind] - object$lambda_seq[lower_lambda_ind])

        return(interp_coef)
    })

    return(do.call(cbind, lambda_res))
}

