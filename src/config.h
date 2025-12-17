/*
 * config.h
 * fastplasso
 *
 * Created by David Kepplinger on 2016-01-22.
 * Copyright (c) 2015 David Kepplinger. All rights reserved.
 *
 * This file is part of the R package fastplasso.
 *
 * fastplasso is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 2 of the License, or
 * (at your option) any later version.
 *
 * fastplasso is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with R. If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef fastplasso_config_h
#define fastplasso_config_h

#ifndef DEBUG
#   define ARMA_NO_DEBUG
#endif

#define NUMERIC_EPS 1e-32

#endif
