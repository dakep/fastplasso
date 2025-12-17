if (require(testthat)) {
  library(fastplasso)
  test_check("fastplasso")
} else {
  warning("'fastplasso' requires 'testthat' for tests.")
}
