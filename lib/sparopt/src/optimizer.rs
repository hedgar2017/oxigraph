use crate::algebra::{
    Expression, GraphPattern, JoinAlgorithm, LeftJoinAlgorithm, MinusAlgorithm, OrderExpression,
};
use crate::statistics::{
    PathConstants, QuadPatternConstants, QuadPatternStatistics, SolutionSample, Statistics,
    constant,
};
use crate::type_inference::{
    VariableType, VariableTypes, infer_expression_type, infer_graph_pattern_types,
};
use oxrdf::vocab::rdf;
use oxrdf::{Literal, NamedNode, Variable};
use spargebra::algebra::{Function, PropertyPathExpression};
use spargebra::term::{GroundTerm, GroundTermPattern, NamedNodePattern};
use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::{max, min};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

pub struct Optimizer;

/// The least count of the quads of a pattern with more quads than were counted
pub const COUNTED_QUADS: usize = 1_000;

/// The size of the solutions of a path with more of them than were counted
const UNCOUNTED_PATHS: usize = 1_000_000_000_000_000;

impl Optimizer {
    pub fn optimize_graph_pattern(pattern: GraphPattern) -> GraphPattern {
        Self::optimize_graph_pattern_with(pattern, &Statistics::default())
    }

    /// Optimizes the pattern for a dataset by the statistics of its quad patterns
    pub fn optimize_graph_pattern_with(
        pattern: GraphPattern,
        statistics: &Statistics<'_>,
    ) -> GraphPattern {
        let pattern = Self::normalize_pattern(pattern, &VariableTypes::default());
        // The size of each part is the one after its filters
        let pattern = Self::push_filters(pattern, Vec::new(), &VariableTypes::default());
        let pattern = Self::reorder_joins(statistics, pattern, &VariableTypes::default());
        Self::push_filters(pattern, Vec::new(), &VariableTypes::default())
    }

    /// Normalize the pattern, discarding any join ordering information
    fn normalize_pattern(pattern: GraphPattern, input_types: &VariableTypes) -> GraphPattern {
        match pattern {
            GraphPattern::QuadPattern {
                subject,
                predicate,
                object,
                graph_name,
            } => GraphPattern::QuadPattern {
                subject,
                predicate,
                object,
                graph_name,
            },
            GraphPattern::Path {
                subject,
                path,
                object,
                graph_name,
            } => GraphPattern::Path {
                subject,
                path,
                object,
                graph_name,
            },
            GraphPattern::Graph { graph_name } => GraphPattern::Graph { graph_name },
            GraphPattern::Join {
                left,
                right,
                algorithm,
            } => GraphPattern::join(
                Self::normalize_pattern(*left, input_types),
                Self::normalize_pattern(*right, input_types),
                algorithm,
            ),
            GraphPattern::LeftJoin {
                left,
                right,
                expression,
                algorithm,
            } => {
                let left = Self::normalize_pattern(*left, input_types);
                let right = Self::normalize_pattern(*right, input_types);
                let mut inner_types = infer_graph_pattern_types(&left, input_types.clone());
                inner_types.intersect_with(infer_graph_pattern_types(&right, input_types.clone()));
                GraphPattern::left_join(
                    left,
                    right,
                    Self::normalize_expression(expression, &inner_types),
                    algorithm,
                )
            }
            #[cfg(feature = "sep-0006")]
            GraphPattern::Lateral { left, right } => {
                let left = Self::normalize_pattern(*left, input_types);
                let left_types = infer_graph_pattern_types(&left, input_types.clone());
                let right = Self::normalize_pattern(*right, &left_types);
                GraphPattern::lateral(left, right)
            }
            GraphPattern::Filter { inner, expression } => {
                let inner = Self::normalize_pattern(*inner, input_types);
                let inner_types = infer_graph_pattern_types(&inner, input_types.clone());
                let expression = Self::normalize_expression(expression, &inner_types);
                let expression_type = infer_expression_type(&expression, &inner_types);
                if expression_type == VariableType::UNDEF {
                    GraphPattern::empty()
                } else {
                    GraphPattern::filter(inner, expression)
                }
            }
            GraphPattern::Union { inner } => GraphPattern::union_all(
                inner
                    .into_iter()
                    .map(|e| Self::normalize_pattern(e, input_types)),
            ),
            GraphPattern::Extend {
                inner,
                variable,
                expression,
            } => {
                let inner = Self::normalize_pattern(*inner, input_types);
                let inner_types = infer_graph_pattern_types(&inner, input_types.clone());
                let expression = Self::normalize_expression(expression, &inner_types);
                let expression_type = infer_expression_type(&expression, &inner_types);
                if expression_type == VariableType::UNDEF {
                    // TODO: valid?
                    inner
                } else {
                    GraphPattern::extend(inner, variable, expression)
                }
            }
            GraphPattern::Minus {
                left,
                right,
                algorithm,
            } => GraphPattern::minus(
                Self::normalize_pattern(*left, input_types),
                Self::normalize_pattern(*right, input_types),
                algorithm,
            ),
            GraphPattern::Values {
                variables,
                bindings,
            } => GraphPattern::values(variables, bindings),
            GraphPattern::OrderBy { inner, expression } => {
                let inner = Self::normalize_pattern(*inner, input_types);
                let inner_types = infer_graph_pattern_types(&inner, input_types.clone());
                GraphPattern::order_by(
                    inner,
                    expression
                        .into_iter()
                        .map(|e| match e {
                            OrderExpression::Asc(e) => {
                                OrderExpression::Asc(Self::normalize_expression(e, &inner_types))
                            }
                            OrderExpression::Desc(e) => {
                                OrderExpression::Desc(Self::normalize_expression(e, &inner_types))
                            }
                        })
                        .collect(),
                )
            }
            GraphPattern::Project { inner, variables } => {
                GraphPattern::project(Self::normalize_pattern(*inner, input_types), variables)
            }
            GraphPattern::Distinct { inner } => {
                GraphPattern::distinct(Self::normalize_pattern(*inner, input_types))
            }
            GraphPattern::Reduced { inner } => {
                GraphPattern::reduced(Self::normalize_pattern(*inner, input_types))
            }
            GraphPattern::Slice {
                inner,
                start,
                length,
            } => GraphPattern::slice(Self::normalize_pattern(*inner, input_types), start, length),
            GraphPattern::Group {
                inner,
                variables,
                aggregates,
            } => {
                // TODO: min, max and sample don't care about DISTINCT
                GraphPattern::group(
                    Self::normalize_pattern(*inner, input_types),
                    variables,
                    aggregates,
                )
            }
            GraphPattern::Service { .. } => {
                // We leave this problem to the remote SPARQL endpoint
                pattern
            }
        }
    }

    fn normalize_expression(expression: Expression, types: &VariableTypes) -> Expression {
        match expression {
            Expression::NamedNode(node) => node.into(),
            Expression::Literal(literal) => literal.into(),
            Expression::Variable(variable) => variable.into(),
            Expression::Or(inner) => Expression::or_all(
                inner
                    .into_iter()
                    .map(|e| Self::normalize_expression(e, types)),
            ),
            Expression::And(inner) => Expression::and_all(
                inner
                    .into_iter()
                    .map(|e| Self::normalize_expression(e, types)),
            ),
            Expression::Equal(left, right) => {
                let left = Self::normalize_expression(*left, types);
                let left_types = infer_expression_type(&left, types);
                let right = Self::normalize_expression(*right, types);
                let right_types = infer_expression_type(&right, types);
                #[allow(unused_mut, clippy::allow_attributes)]
                let mut must_use_equal = left_types.literal && right_types.literal;
                #[cfg(feature = "sparql-12")]
                {
                    must_use_equal = must_use_equal || left_types.triple && right_types.triple;
                }
                if must_use_equal {
                    Expression::equal(left, right)
                } else {
                    Expression::same_term(left, right)
                }
            }
            Expression::SameTerm(left, right) => Expression::same_term(
                Self::normalize_expression(*left, types),
                Self::normalize_expression(*right, types),
            ),
            Expression::Greater(left, right) => Expression::greater(
                Self::normalize_expression(*left, types),
                Self::normalize_expression(*right, types),
            ),
            Expression::GreaterOrEqual(left, right) => Expression::greater_or_equal(
                Self::normalize_expression(*left, types),
                Self::normalize_expression(*right, types),
            ),
            Expression::Less(left, right) => Expression::less(
                Self::normalize_expression(*left, types),
                Self::normalize_expression(*right, types),
            ),
            Expression::LessOrEqual(left, right) => Expression::less_or_equal(
                Self::normalize_expression(*left, types),
                Self::normalize_expression(*right, types),
            ),
            Expression::Add(left, right) => {
                Self::normalize_expression(*left, types) + Self::normalize_expression(*right, types)
            }
            Expression::Subtract(left, right) => {
                Self::normalize_expression(*left, types) - Self::normalize_expression(*right, types)
            }
            Expression::Multiply(left, right) => {
                Self::normalize_expression(*left, types) * Self::normalize_expression(*right, types)
            }
            Expression::Divide(left, right) => {
                Self::normalize_expression(*left, types) / Self::normalize_expression(*right, types)
            }
            Expression::UnaryPlus(inner) => {
                Expression::unary_plus(Self::normalize_expression(*inner, types))
            }
            Expression::UnaryMinus(inner) => -Self::normalize_expression(*inner, types),
            Expression::Not(inner) => !Self::normalize_expression(*inner, types),
            Expression::Exists(inner) => Expression::exists(Self::normalize_pattern(*inner, types)),
            Expression::Bound(variable) => {
                let t = types.get(&variable);
                if !t.undef {
                    true.into()
                } else if t == VariableType::UNDEF {
                    false.into()
                } else {
                    Expression::Bound(variable)
                }
            }
            Expression::If(cond, then, els) => Expression::if_cond(
                Self::normalize_expression(*cond, types),
                Self::normalize_expression(*then, types),
                Self::normalize_expression(*els, types),
            ),
            Expression::Coalesce(inners) => Expression::coalesce(
                inners
                    .into_iter()
                    .map(|e| Self::normalize_expression(e, types))
                    .collect(),
            ),
            Expression::FunctionCall(name, args) => Expression::call(
                name,
                args.into_iter()
                    .map(|e| Self::normalize_expression(e, types))
                    .collect(),
            ),
        }
    }

    fn push_filters(
        pattern: GraphPattern,
        mut filters: Vec<Expression>,
        input_types: &VariableTypes,
    ) -> GraphPattern {
        match pattern {
            GraphPattern::QuadPattern { .. }
            | GraphPattern::Path { .. }
            | GraphPattern::Graph { .. }
            | GraphPattern::Values { .. } => {
                GraphPattern::filter(pattern, Expression::and_all(filters))
            }
            GraphPattern::Join {
                left,
                right,
                algorithm,
            } => {
                let left_types = infer_graph_pattern_types(&left, input_types.clone());
                let right_types = infer_graph_pattern_types(&right, input_types.clone());
                let mut left_filters = Vec::new();
                let mut right_filters = Vec::new();
                let mut final_filters = Vec::new();
                for filter in filters {
                    let push_left = is_decided_by(&filter, &left_types, &right_types);
                    let push_right = is_decided_by(&filter, &right_types, &left_types);
                    if push_left {
                        if push_right {
                            left_filters.push(filter.clone());
                            right_filters.push(filter);
                        } else {
                            left_filters.push(filter);
                        }
                    } else if push_right {
                        right_filters.push(filter);
                    } else {
                        final_filters.push(filter);
                    }
                }
                GraphPattern::filter(
                    GraphPattern::join(
                        Self::push_filters(*left, left_filters, input_types),
                        Self::push_filters(*right, right_filters, input_types),
                        algorithm,
                    ),
                    Expression::and_all(final_filters),
                )
            }
            #[cfg(feature = "sep-0006")]
            GraphPattern::Lateral { left, right } => {
                let left_types = infer_graph_pattern_types(&left, input_types.clone());
                let right_types = infer_graph_pattern_types(&right, input_types.clone());
                let mut left_filters = Vec::new();
                let mut right_filters = Vec::new();
                for filter in filters {
                    let push_left = is_decided_by(&filter, &left_types, &right_types);
                    if push_left {
                        left_filters.push(filter);
                    } else {
                        right_filters.push(filter);
                    }
                }
                let left = Self::push_filters(*left, left_filters, input_types);
                let right = Self::push_filters(*right, right_filters, &left_types);
                if let GraphPattern::Filter {
                    inner: inner_right,
                    expression,
                } = right
                {
                    // We prefer to have filter out of the lateral rather than inside the right part
                    GraphPattern::filter(GraphPattern::lateral(left, *inner_right), expression)
                } else {
                    GraphPattern::lateral(left, right)
                }
            }
            GraphPattern::LeftJoin {
                left,
                right,
                expression,
                algorithm,
            } => {
                let left_types = infer_graph_pattern_types(&left, input_types.clone());
                let right_types = infer_graph_pattern_types(&right, input_types.clone());
                let mut left_filters = Vec::new();
                let mut right_filters = Vec::new();
                let mut final_filters = Vec::new();
                for filter in filters {
                    let push_left = is_decided_by(&filter, &left_types, &right_types);
                    if push_left {
                        left_filters.push(filter);
                    } else {
                        final_filters.push(filter);
                    }
                }
                let expression = if expression.effective_boolean_value().is_none()
                    && (are_all_expression_variables_bound(&expression, &right_types)
                        || are_no_expression_variables_bound(&expression, &left_types))
                {
                    right_filters.push(expression);
                    true.into()
                } else {
                    expression
                };
                GraphPattern::filter(
                    GraphPattern::left_join(
                        Self::push_filters(*left, left_filters, input_types),
                        Self::push_filters(*right, right_filters, input_types),
                        expression,
                        algorithm,
                    ),
                    Expression::and_all(final_filters),
                )
            }
            GraphPattern::Minus {
                left,
                right,
                algorithm,
            } => GraphPattern::minus(
                Self::push_filters(*left, filters, input_types),
                Self::push_filters(*right, Vec::new(), input_types),
                algorithm,
            ),
            GraphPattern::Extend {
                inner,
                expression,
                variable,
            } => {
                // TODO: handle the case where the filter overrides an expression variable (should not happen in SPARQL but allowed in the algebra)
                let mut inner_filters = Vec::new();
                let mut final_filters = Vec::new();
                for filter in filters {
                    let extend_variable_used =
                        filter.used_variables().into_iter().any(|v| *v == variable);
                    if extend_variable_used {
                        final_filters.push(filter);
                    } else {
                        inner_filters.push(filter);
                    }
                }
                GraphPattern::filter(
                    GraphPattern::extend(
                        Self::push_filters(*inner, inner_filters, input_types),
                        variable,
                        expression,
                    ),
                    Expression::and_all(final_filters),
                )
            }
            GraphPattern::Filter { inner, expression } => {
                if let Expression::And(expressions) = expression {
                    filters.extend(expressions)
                } else {
                    filters.push(expression)
                }
                Self::push_filters(*inner, filters, input_types)
            }
            GraphPattern::Union { inner } => GraphPattern::union_all(
                inner
                    .into_iter()
                    .map(|c| Self::push_filters(c, filters.clone(), input_types)),
            ),
            GraphPattern::Slice {
                inner,
                start,
                length,
            } => GraphPattern::filter(
                GraphPattern::slice(
                    Self::push_filters(*inner, Vec::new(), input_types),
                    start,
                    length,
                ),
                Expression::and_all(filters),
            ),
            GraphPattern::Distinct { inner } => {
                GraphPattern::distinct(Self::push_filters(*inner, filters, input_types))
            }
            GraphPattern::Reduced { inner } => {
                GraphPattern::reduced(Self::push_filters(*inner, filters, input_types))
            }
            GraphPattern::Project { inner, variables } => {
                let mut inner_filters = Vec::new();
                let mut final_filters = Vec::new();
                for filter in filters {
                    if filter
                        .used_variables()
                        .into_iter()
                        .all(|variable| variables.contains(variable))
                    {
                        inner_filters.push(filter);
                    } else {
                        // Variables not projected by a subquery are not in scope outside of it.
                        // Pushing such a filter would make the subquery's hidden bindings visible
                        // to the filter, in particular for correlated EXISTS expressions.
                        final_filters.push(filter);
                    }
                }
                GraphPattern::filter(
                    GraphPattern::project(
                        Self::push_filters(*inner, inner_filters, input_types),
                        variables,
                    ),
                    Expression::and_all(final_filters),
                )
            }
            GraphPattern::OrderBy { inner, expression } => {
                GraphPattern::order_by(Self::push_filters(*inner, filters, input_types), expression)
            }
            GraphPattern::Service { .. } => {
                // TODO: we can be smart and push some filters
                // But we need to check the behavior of SILENT that can transform no results into a singleton
                GraphPattern::filter(pattern, Expression::and_all(filters))
            }
            GraphPattern::Group {
                inner,
                variables,
                aggregates,
            } => GraphPattern::filter(
                GraphPattern::group(
                    Self::push_filters(*inner, Vec::new(), input_types),
                    variables,
                    aggregates,
                ),
                Expression::and_all(filters),
            ),
        }
    }

    fn reorder_joins(
        statistics: &Statistics<'_>,
        pattern: GraphPattern,
        input_types: &VariableTypes,
    ) -> GraphPattern {
        match pattern {
            GraphPattern::QuadPattern { .. }
            | GraphPattern::Path { .. }
            | GraphPattern::Values { .. }
            | GraphPattern::Graph { .. } => pattern,
            GraphPattern::Join { .. } => {
                Self::reorder_join(statistics, pattern, Vec::new(), input_types)
            }
            #[cfg(feature = "sep-0006")]
            GraphPattern::Lateral { left, right } => {
                let left_types = infer_graph_pattern_types(&left, input_types.clone());
                let left = Self::reorder_joins(statistics, *left, input_types);
                let right =
                    Self::reorder_joins(&statistics.after(&left, input_types), *right, &left_types);
                GraphPattern::lateral(left, right)
            }
            GraphPattern::LeftJoin {
                left,
                right,
                expression,
                ..
            } => {
                let left = Self::reorder_joins(statistics, *left, input_types);
                let left_types = infer_graph_pattern_types(&left, input_types.clone());
                let expression = {
                    let mut types = left_types.clone();
                    types.intersect_with(infer_graph_pattern_types(&right, input_types.clone()));
                    Self::reorder_exists(statistics, expression, &types)
                };
                #[cfg(feature = "sep-0006")]
                {
                    let initial_right_types =
                        infer_graph_pattern_types(&right, input_types.clone());
                    if has_common_variables(&left_types, &initial_right_types, input_types) {
                        let lateral_cost =
                            estimate_graph_pattern_size(statistics, &left, input_types)
                                .saturating_mul(estimate_graph_pattern_size(
                                    statistics,
                                    &right,
                                    &left_types,
                                ));
                        let keys =
                            join_key_variables(&left_types, &initial_right_types, input_types);
                        let join_cost = estimate_graph_pattern_size(statistics, &left, input_types)
                            .saturating_mul(estimate_graph_pattern_size(
                                statistics,
                                &right,
                                input_types,
                            ))
                            .saturating_div(
                                1_000_usize.saturating_pow(keys.len().try_into().unwrap()),
                            );

                        // The join reads each solution of the right side at least once
                        let read_by_join =
                            estimate_graph_pattern_size(statistics, &right, input_types);
                        if lateral_cost <= join_cost.saturating_mul(100).max(read_by_join) {
                            let right_for_lateral = Self::reorder_joins(
                                &statistics.after(&left, input_types),
                                (*right).clone(),
                                &left_types,
                            );
                            if is_fit_for_for_loop_join(
                                &right_for_lateral,
                                input_types,
                                &left_types,
                            ) {
                                return GraphPattern::lateral(
                                    left,
                                    GraphPattern::left_join(
                                        GraphPattern::empty_singleton(),
                                        right_for_lateral,
                                        expression,
                                        LeftJoinAlgorithm::HashBuildRightProbeLeft {
                                            keys: Vec::new(),
                                        },
                                    ),
                                );
                            }
                        }
                    }
                }
                let right = Self::reorder_joins(statistics, *right, input_types);
                let right_types = infer_graph_pattern_types(&right, input_types.clone());
                GraphPattern::left_join(
                    left,
                    right,
                    expression,
                    LeftJoinAlgorithm::HashBuildRightProbeLeft {
                        keys: join_key_variables(&left_types, &right_types, input_types),
                    },
                )
            }
            GraphPattern::Minus { left, right, .. } => {
                let left = Self::reorder_joins(statistics, *left, input_types);
                let left_types = infer_graph_pattern_types(&left, input_types.clone());
                let right = Self::reorder_joins(statistics, *right, input_types);
                let right_types = infer_graph_pattern_types(&right, input_types.clone());
                GraphPattern::minus(
                    left,
                    right,
                    MinusAlgorithm::HashBuildRightProbeLeft {
                        keys: join_key_variables(&left_types, &right_types, input_types),
                    },
                )
            }
            GraphPattern::Extend {
                inner,
                expression,
                variable,
            } => {
                let expression =
                    Self::reorder_expression(statistics, expression, &inner, input_types);
                let inner = Self::reorder_joins(statistics, *inner, input_types);
                if statistics.is_empty()
                    || expression.has_exists()
                    || !expression.collect_inputs(&mut HashSet::new())
                    || input_types.get(&variable) != VariableType::UNDEF
                {
                    return GraphPattern::extend(inner, variable, expression);
                }
                match Self::extend_part(inner, &variable, &expression, input_types) {
                    Ok(extended) => extended,
                    Err(inner) => GraphPattern::extend(*inner, variable, expression),
                }
            }
            GraphPattern::Filter { inner, expression } => {
                Self::reorder_join(statistics, *inner, conjuncts(expression), input_types)
            }
            GraphPattern::Union { inner } => GraphPattern::union_all(
                inner
                    .into_iter()
                    .map(|c| Self::reorder_joins(statistics, c, input_types)),
            ),
            GraphPattern::Slice {
                inner,
                start,
                length,
            } => GraphPattern::slice(
                Self::reorder_joins(statistics, *inner, input_types),
                start,
                length,
            ),
            GraphPattern::Distinct { inner } => {
                GraphPattern::distinct(Self::reorder_joins(statistics, *inner, input_types))
            }
            GraphPattern::Reduced { inner } => {
                GraphPattern::reduced(Self::reorder_joins(statistics, *inner, input_types))
            }
            GraphPattern::Project { inner, variables } => {
                // Only the values of the projected variables come into a projection
                GraphPattern::project(
                    Self::reorder_joins(statistics, *inner, &input_types.restricted_to(&variables)),
                    variables,
                )
            }
            GraphPattern::OrderBy { inner, expression } => GraphPattern::order_by(
                Self::reorder_joins(statistics, *inner, input_types),
                expression,
            ),
            GraphPattern::Service { .. } => {
                // We don't do join reordering inside of SERVICE calls, we don't know about cardinalities
                pattern
            }
            GraphPattern::Group {
                inner,
                variables,
                aggregates,
            } => GraphPattern::group(
                Self::reorder_joins(statistics, *inner, input_types),
                variables,
                aggregates,
            ),
        }
    }

    /// Computes the variable in the part of a join that has all the values of the expression, once for
    /// each solution of this part and not for each one of the join.
    ///
    /// It is the pattern as it was if no part of a join has all of them.
    fn extend_part(
        pattern: GraphPattern,
        variable: &Variable,
        expression: &Expression,
        input_types: &VariableTypes,
    ) -> Result<GraphPattern, Box<GraphPattern>> {
        let is_whole = |part: &GraphPattern| {
            let types = infer_graph_pattern_types(part, input_types.clone());
            let mut variables = HashSet::new();
            expression.collect_inputs(&mut variables);
            variables.iter().any(|v| input_types.get(v).undef)
                && are_all_expression_variables_bound(expression, &types)
        };
        let is_without = |part: &GraphPattern| {
            let mut variables = HashSet::new();
            part.collect_inputs(&mut variables);
            !variables.contains(variable)
        };
        let extend = |part: GraphPattern| {
            Self::extend_part(part, variable, expression, input_types)
                .unwrap_or_else(|p| GraphPattern::extend(*p, variable.clone(), expression.clone()))
        };
        match pattern {
            GraphPattern::Join {
                left,
                right,
                algorithm,
            } => {
                if is_whole(&left) && is_without(&right) {
                    Ok(GraphPattern::join(extend(*left), *right, algorithm))
                } else if is_whole(&right) && is_without(&left) {
                    Ok(GraphPattern::join(*left, extend(*right), algorithm))
                } else {
                    Err(Box::new(GraphPattern::Join {
                        left,
                        right,
                        algorithm,
                    }))
                }
            }
            #[cfg(feature = "sep-0006")]
            GraphPattern::Lateral { left, right } => {
                if is_whole(&left) && is_without(&right) {
                    Ok(GraphPattern::lateral(extend(*left), *right))
                } else {
                    Err(Box::new(GraphPattern::Lateral { left, right }))
                }
            }
            GraphPattern::LeftJoin {
                left,
                right,
                expression: condition,
                algorithm,
            } => {
                let mut variables = HashSet::new();
                condition.collect_inputs(&mut variables);
                if is_whole(&left) && is_without(&right) && !variables.contains(variable) {
                    Ok(GraphPattern::left_join(
                        extend(*left),
                        *right,
                        condition,
                        algorithm,
                    ))
                } else {
                    Err(Box::new(GraphPattern::LeftJoin {
                        left,
                        right,
                        expression: condition,
                        algorithm,
                    }))
                }
            }
            GraphPattern::Filter {
                inner,
                expression: condition,
            } => {
                let mut variables = HashSet::new();
                condition.collect_inputs(&mut variables);
                if variables.contains(variable) {
                    return Err(Box::new(GraphPattern::Filter {
                        inner,
                        expression: condition,
                    }));
                }
                match Self::extend_part(*inner, variable, expression, input_types) {
                    Ok(inner) => Ok(GraphPattern::filter(inner, condition)),
                    Err(inner) => Err(Box::new(GraphPattern::Filter {
                        inner,
                        expression: condition,
                    })),
                }
            }
            GraphPattern::Extend {
                inner,
                variable: other,
                expression: value,
            } => {
                let mut variables = HashSet::new();
                value.collect_inputs(&mut variables);
                let is_before = !variables.contains(variable) && other != *variable && {
                    let mut variables = HashSet::new();
                    expression.collect_inputs(&mut variables);
                    !variables.contains(&other)
                };
                if !is_before {
                    return Err(Box::new(GraphPattern::Extend {
                        inner,
                        variable: other,
                        expression: value,
                    }));
                }
                match Self::extend_part(*inner, variable, expression, input_types) {
                    Ok(inner) => Ok(GraphPattern::extend(inner, other, value)),
                    Err(inner) => Err(Box::new(GraphPattern::Extend {
                        inner,
                        variable: other,
                        expression: value,
                    })),
                }
            }
            other => Err(Box::new(other)),
        }
    }

    /// Orders the children of a join, each filtered by `filters`, by the cost of the join.
    ///
    /// Of the join of always the two parts with the least cost, and of the joins of one child after
    /// the other from each of a few of the smallest children, it is the one with the least cost.
    /// Each child is planned for the variables that already have a value when it is evaluated.
    fn reorder_join(
        statistics: &Statistics<'_>,
        pattern: GraphPattern,
        mut filters: Vec<Expression>,
        input_types: &VariableTypes,
    ) -> GraphPattern {
        /// The most solutions for each of which a part without a common variable is evaluated again
        const FEW: f64 = 16.;

        // We flatten the join operation, also through a filter on only the variables of its pattern
        let mut children = Vec::new();
        let mut todo = vec![pattern];
        while let Some(e) = todo.pop() {
            match e {
                GraphPattern::Join { left, right, .. } => {
                    todo.push(*right);
                    todo.push(*left);
                }
                GraphPattern::Filter { inner, expression }
                    if are_all_expression_variables_bound(
                        &expression,
                        &infer_graph_pattern_types(&inner, input_types.clone()),
                    ) =>
                {
                    filters.extend(conjuncts(expression));
                    todo.push(*inner);
                }
                child => children.push(child),
            }
        }
        let mut unique = Vec::with_capacity(filters.len());
        for filter in filters {
            if !unique.contains(&filter) {
                unique.push(filter);
            }
        }
        let mut filters = unique;
        if children.is_empty() {
            return GraphPattern::filter(
                GraphPattern::empty_singleton(),
                Expression::and_all(filters),
            );
        }

        let children = children
            .into_iter()
            .map(|pattern| JoinChild::new(pattern, &filters, input_types))
            .collect::<Vec<_>>();
        let planner = JoinPlanner {
            statistics,
            equalities: if statistics.is_empty() {
                Vec::new()
            } else {
                filters
                    .iter()
                    .filter_map(|filter| ComputedEquality::new(filter, &children))
                    .collect()
            },
            filters: &filters,
            children: &children,
            input_types,
            counts: RefCell::default(),
        };

        let mut components = planner
            .components(&(0..children.len()).collect::<Vec<_>>(), &[])
            .into_iter()
            .map(|members| planner.plan(&members))
            .collect::<Vec<_>>();
        components.sort_by(|a, b| a.rows.total_cmp(&b.rows));
        let planned_rows = components.iter().map(|c| c.rows).product::<f64>();
        let planned_cost = components.iter().map(|c| c.cost).sum::<f64>() + planned_rows;
        let has_input = |pattern: &GraphPattern| {
            let mut has_input = false;
            pattern.lookup_used_variables(&mut |v| has_input |= !input_types.get(v).undef);
            has_input
        };
        let joined = components
            .into_iter()
            .map(|component| (component.pattern, component.rows))
            .reduce(|(left, left_rows), (right, right_rows)| {
                let rows = left_rows * right_rows;
                #[cfg(feature = "sep-0006")]
                {
                    // Two parts with only variables from before the join in common: the solutions of
                    // each are few, and so the join may be a part of a for loop itself
                    if left_rows <= FEW
                        && has_input(&right)
                        && is_fit_for_for_loop_join(
                            &right,
                            input_types,
                            &infer_graph_pattern_types(&left, input_types.clone()),
                        )
                    {
                        return (GraphPattern::lateral(left, right), rows);
                    }
                }
                let keys = join_key_variables(
                    &infer_graph_pattern_types(&left, input_types.clone()),
                    &infer_graph_pattern_types(&right, input_types.clone()),
                    input_types,
                );
                let algorithm = JoinAlgorithm::HashBuildLeftProbeRight { keys };
                (GraphPattern::join(left, right, algorithm), rows)
            })
            .unwrap()
            .0;
        // The patterns of an `EXISTS` are planned for the solutions of the join
        if filters.iter().any(Expression::has_exists) {
            let joined_types = infer_graph_pattern_types(&joined, input_types.clone());
            let joined_statistics = statistics.after(&joined, input_types);
            filters = filters
                .into_iter()
                .map(|filter| Self::reorder_exists(&joined_statistics, filter, &joined_types))
                .collect();
        }
        let planned = GraphPattern::filter(joined, Expression::and_all(filters));
        statistics.insert_planned(&planned, input_types, planned_rows, planned_cost);
        planned
    }

    /// Reorders the joins of the `EXISTS` patterns of an expression on the solutions of `inner`.
    fn reorder_expression(
        statistics: &Statistics<'_>,
        expression: Expression,
        inner: &GraphPattern,
        input_types: &VariableTypes,
    ) -> Expression {
        Self::reorder_exists(
            statistics,
            expression,
            &infer_graph_pattern_types(inner, input_types.clone()),
        )
    }

    /// Reorders the joins of the `EXISTS` patterns of an expression: each of them is evaluated for
    /// a solution with the variables of `types`, like the right side of a for loop join.
    fn reorder_exists(
        statistics: &Statistics<'_>,
        expression: Expression,
        types: &VariableTypes,
    ) -> Expression {
        let one =
            |inner: Box<Expression>| Box::new(Self::reorder_exists(statistics, *inner, types));
        let all = |inner: Vec<Expression>| {
            inner
                .into_iter()
                .map(|e| Self::reorder_exists(statistics, e, types))
                .collect()
        };
        match expression {
            Expression::NamedNode(_)
            | Expression::Literal(_)
            | Expression::Variable(_)
            | Expression::Bound(_) => expression,
            Expression::Exists(inner) => {
                Expression::Exists(Box::new(Self::reorder_joins(statistics, *inner, types)))
            }
            Expression::Or(inner) => Expression::Or(all(inner)),
            Expression::And(inner) => Expression::And(all(inner)),
            Expression::Coalesce(inner) => Expression::Coalesce(all(inner)),
            Expression::FunctionCall(name, inner) => Expression::FunctionCall(name, all(inner)),
            Expression::Equal(a, b) => Expression::Equal(one(a), one(b)),
            Expression::SameTerm(a, b) => Expression::SameTerm(one(a), one(b)),
            Expression::Greater(a, b) => Expression::Greater(one(a), one(b)),
            Expression::GreaterOrEqual(a, b) => Expression::GreaterOrEqual(one(a), one(b)),
            Expression::Less(a, b) => Expression::Less(one(a), one(b)),
            Expression::LessOrEqual(a, b) => Expression::LessOrEqual(one(a), one(b)),
            Expression::Add(a, b) => Expression::Add(one(a), one(b)),
            Expression::Subtract(a, b) => Expression::Subtract(one(a), one(b)),
            Expression::Multiply(a, b) => Expression::Multiply(one(a), one(b)),
            Expression::Divide(a, b) => Expression::Divide(one(a), one(b)),
            Expression::UnaryPlus(e) => Expression::UnaryPlus(one(e)),
            Expression::UnaryMinus(e) => Expression::UnaryMinus(one(e)),
            Expression::Not(e) => Expression::Not(one(e)),
            Expression::If(a, b, c) => Expression::If(one(a), one(b), one(c)),
        }
    }
}

#[expect(clippy::cast_precision_loss)]
fn float(size: usize) -> f64 {
    size as f64
}

/// The pattern as it is evaluated: each filter as soon as its variables have a value
pub(crate) fn with_filters_pushed<'a>(
    pattern: &'a GraphPattern,
    input_types: &VariableTypes,
) -> Cow<'a, GraphPattern> {
    if matches!(
        pattern,
        GraphPattern::QuadPattern { .. } | GraphPattern::Path { .. } | GraphPattern::Values { .. }
    ) {
        Cow::Borrowed(pattern)
    } else {
        Cow::Owned(Optimizer::push_filters(
            pattern.clone(),
            Vec::new(),
            input_types,
        ))
    }
}

/// The function of the key of a value in a join by an equality: two equal values always have the same key.
pub const EQUALITY_KEY: &str = "http://oxigraph.org/function#equalityKey";

/// The expressions that are all true if and only if the expression is
fn conjuncts(expression: Expression) -> Vec<Expression> {
    match expression {
        Expression::And(inner) => inner,
        single => vec![single],
    }
}

/// The variable of a filter that is only true for its values of a list of constants, and that list
pub(crate) fn constants_of_variable(filter: &Expression) -> Option<(&Variable, Vec<GroundTerm>)> {
    fn constant_of(filter: &Expression) -> Option<(&Variable, GroundTerm)> {
        let (Expression::SameTerm(left, right) | Expression::Equal(left, right)) = filter else {
            return None;
        };
        let is_same_term = matches!(filter, Expression::SameTerm(..));
        match (left.as_ref(), right.as_ref()) {
            (Expression::Variable(variable), Expression::NamedNode(constant))
            | (Expression::NamedNode(constant), Expression::Variable(variable)) => {
                Some((variable, constant.clone().into()))
            }
            // An other literal may have an equal value
            (Expression::Variable(variable), Expression::Literal(constant))
            | (Expression::Literal(constant), Expression::Variable(variable))
                if is_same_term =>
            {
                Some((variable, constant.clone().into()))
            }
            _ => None,
        }
    }
    let Expression::Or(filters) = filter else {
        return constant_of(filter).map(|(variable, constant)| (variable, vec![constant]));
    };
    let mut constants = Vec::with_capacity(filters.len());
    let mut variable = None;
    for filter in filters {
        let (other, constant) = constant_of(filter)?;
        if *variable.get_or_insert(other) != other {
            return None;
        }
        if !constants.contains(&constant) {
            constants.push(constant);
        }
    }
    Some((variable?, constants))
}

/// The part of the solutions that a filter keeps, an estimate that is the same for each dataset
fn selectivity(filter: &Expression) -> f64 {
    let is_constant =
        |e: &Expression| matches!(e, Expression::NamedNode(_) | Expression::Literal(_));
    match filter {
        Expression::Equal(left, right) | Expression::SameTerm(left, right) => {
            // Many terms have the same datatype or the same language
            let is_kind = |e: &Expression| {
                matches!(
                    e,
                    Expression::FunctionCall(Function::Datatype | Function::Lang, _)
                )
            };
            if is_kind(left) || is_kind(right) {
                0.5
            } else if is_constant(left) || is_constant(right) {
                0.001
            } else {
                0.01
            }
        }
        Expression::Or(inner) => inner.iter().map(selectivity).sum::<f64>().min(0.9),
        Expression::And(inner) => inner.iter().map(selectivity).product(),
        Expression::Not(inner) => (1. - selectivity(inner)).max(0.1),
        Expression::FunctionCall(
            Function::Contains | Function::StrStarts | Function::StrEnds | Function::Regex,
            _,
        ) => 0.05,
        Expression::FunctionCall(
            Function::IsIri | Function::IsBlank | Function::IsLiteral | Function::IsNumeric,
            _,
        ) => 0.7,
        _ => 0.5,
    }
}

/// The cost of the evaluation of a pattern once: the count of the solutions that its parts have
fn estimate_cost(
    statistics: &Statistics<'_>,
    pattern: &GraphPattern,
    input_types: &VariableTypes,
) -> f64 {
    /// The cost of a quad of a scan of the dataset: the filters read its terms
    const WHOLE_DATASET: f64 = 10.;
    /// The cost of a solution in the table of a hash join, to a look up in an index
    const HASHED: f64 = 0.5;

    if let Some((_, cost)) = statistics.planned(pattern, input_types) {
        return cost;
    }
    let size = |pattern: &GraphPattern, types: &VariableTypes| {
        float(estimate_graph_pattern_size(statistics, pattern, types))
    };
    let cost = |pattern: &GraphPattern| estimate_cost(statistics, pattern, input_types);
    match pattern {
        GraphPattern::QuadPattern { .. } if is_any_quad(pattern, input_types) => {
            WHOLE_DATASET * size(pattern, input_types)
        }
        GraphPattern::Values { .. }
        | GraphPattern::QuadPattern { .. }
        | GraphPattern::Path { .. }
        | GraphPattern::Graph { .. } => size(pattern, input_types),
        #[cfg(feature = "sep-0006")]
        GraphPattern::Lateral { left, right } => {
            let left_types = infer_graph_pattern_types(left, input_types.clone());
            cost(left)
                + size(left, input_types) * (1. + estimate_cost(statistics, right, &left_types))
        }
        GraphPattern::Join { left, right, .. } => {
            cost(left)
                + cost(right)
                + HASHED * (size(left, input_types) + size(right, input_types))
                + size(pattern, input_types)
        }
        GraphPattern::LeftJoin { left, right, .. } | GraphPattern::Minus { left, right, .. } => {
            cost(left) + cost(right) + HASHED * (size(left, input_types) + size(right, input_types))
        }
        GraphPattern::Union { inner } => inner.iter().map(cost).sum(),
        GraphPattern::Filter { inner, .. }
        | GraphPattern::Extend { inner, .. }
        | GraphPattern::OrderBy { inner, .. }
        | GraphPattern::Project { inner, .. }
        | GraphPattern::Distinct { inner, .. }
        | GraphPattern::Reduced { inner, .. }
        | GraphPattern::Slice { inner, .. }
        | GraphPattern::Group { inner, .. }
        | GraphPattern::Service { inner, .. } => cost(inner),
    }
}

/// An equality of a filter between two expressions, each with a variable
struct ComputedEquality<'a> {
    left: &'a Expression,
    right: &'a Expression,
}

impl<'a> ComputedEquality<'a> {
    fn new(filter: &'a Expression, children: &[JoinChild]) -> Option<Self> {
        let (Expression::Equal(left, right) | Expression::SameTerm(left, right)) = filter else {
            return None;
        };
        let is_side = |side: &Expression| {
            let variables = side.used_variables();
            !side.has_exists()
                && !variables.is_empty()
                && variables.into_iter().all(|variable| {
                    // Its value never changes with an other child: each child with the variable
                    // always gives it one, or only one child has it
                    let mut with_variable = children
                        .iter()
                        .map(|child| child.types.get(variable))
                        .filter(|t| *t != VariableType::UNDEF);
                    let Some(first) = with_variable.next() else {
                        return false;
                    };
                    let mut others = with_variable.peekable();
                    others.peek().is_none() || !first.undef && others.all(|t| !t.undef)
                })
        };
        (is_side(left) && is_side(right)).then_some(Self { left, right })
    }

    /// The side on only the variables of a part of the join and the side on only the ones of an other
    fn between(
        &self,
        one: &VariableTypes,
        other: &VariableTypes,
    ) -> Option<(&'a Expression, &'a Expression)> {
        let is_on = |side: &Expression, types: &VariableTypes| {
            side.used_variables()
                .into_iter()
                .all(|variable| types.get(variable) != VariableType::UNDEF)
        };
        [(self.left, self.right), (self.right, self.left)]
            .into_iter()
            .find(|(a, b)| is_on(a, one) && is_on(b, other) && !is_on(a, other) && !is_on(b, one))
    }

    /// The key of the value of a side, a constant for an error: the filter is an error too
    fn key(side: &Expression) -> Expression {
        Expression::coalesce(vec![
            Expression::call(
                Function::Custom(NamedNode::new_unchecked(EQUALITY_KEY)),
                vec![side.clone()],
            ),
            Literal::from("").into(),
        ])
    }
}

/// A child of a join
struct JoinChild {
    pattern: GraphPattern,
    types: VariableTypes,
    variables: Vec<Variable>,
    /// Its variables that have a value from before the join
    inputs: Vec<Variable>,
    /// A variable of the child with its only values by the filters of the join
    constants: Option<(Variable, Vec<GroundTerm>)>,
    /// The part of its solutions that the filters of the join keep
    selectivity: f64,
    /// The plans of the child by which of its variables have a value before it
    accesses: RefCell<HashMap<Vec<bool>, ChildAccess>>,
}

/// A plan of a child of a join, for one solution of the children before it
#[derive(Clone)]
struct ChildAccess {
    pattern: GraphPattern,
    /// The count of the solutions that it reads
    read: f64,
    /// The count of its solutions before the filters
    size: f64,
    /// The count of its solutions after the filters
    rows: f64,
}

impl JoinChild {
    fn new(pattern: GraphPattern, filters: &[Expression], input_types: &VariableTypes) -> Self {
        let types = infer_graph_pattern_types(&pattern, input_types.clone());
        let mut constants: Option<(Variable, Vec<GroundTerm>)> = None;
        let mut kept = 1.;
        for filter in filters {
            if !are_all_expression_variables_bound(filter, &types)
                || filter
                    .used_variables()
                    .into_iter()
                    .all(|v| !input_types.get(v).undef)
            {
                continue;
            }
            match constants_of_variable(filter) {
                Some((variable, values))
                    if input_types.get(variable).undef
                        && constants
                            .as_ref()
                            .is_none_or(|(_, c)| values.len() < c.len()) =>
                {
                    constants = Some((variable.clone(), values));
                }
                _ => kept *= selectivity(filter),
            }
        }
        let mut variables = Vec::new();
        pattern.lookup_used_variables(&mut |variable| {
            if !variables.contains(variable) {
                variables.push(variable.clone());
            }
        });
        Self {
            pattern,
            types,
            inputs: variables
                .iter()
                .filter(|variable| has_value(input_types, variable))
                .cloned()
                .collect(),
            variables,
            constants,
            selectivity: kept,
            accesses: RefCell::new(HashMap::new()),
        }
    }

    /// The count of the values of each of its variables in its `rows` solutions
    fn values(
        &self,
        statistics: &Statistics<'_>,
        input_types: &VariableTypes,
        rows: f64,
    ) -> HashMap<Variable, f64> {
        let size = |types: &VariableTypes| {
            float(estimate_graph_pattern_size(statistics, &self.pattern, types).max(1))
        };
        let whole = size(input_types);
        self.variables
            .iter()
            .filter(|variable| input_types.get(variable).undef)
            .map(|variable| {
                let mut of_one = input_types.clone();
                of_one.set(variable.clone(), VariableType::TERM);
                (variable.clone(), (whole / size(&of_one)).min(rows).max(1.))
            })
            .collect()
    }

    /// The part of the solutions before the child that it keeps, if it gives none of its variables a
    /// value
    fn matched(&self, statistics: &Statistics<'_>, known: &VariableTypes) -> f64 {
        /// The part without a better estimate
        const MATCHED: f64 = 0.5;

        if self.variables.is_empty() || !self.variables.iter().all(|v| has_value(known, v)) {
            return 1.;
        }
        let (GraphPattern::QuadPattern {
            subject: GroundTermPattern::Variable(first),
            object: GroundTermPattern::Variable(second),
            ..
        }
        | GraphPattern::Path {
            subject: GroundTermPattern::Variable(first),
            object: GroundTermPattern::Variable(second),
            ..
        }) = &self.pattern
        else {
            return MATCHED;
        };
        // The quads of one subject with one of all the objects
        let size = |variables: &[&Variable]| {
            let mut types = VariableTypes::default();
            for variable in variables {
                types.set((*variable).clone(), VariableType::TERM);
            }
            float(estimate_graph_pattern_size(statistics, &self.pattern, &types).max(1))
        };
        (size(&[first]) * size(&[second]) / size(&[])).clamp(0.0001, 1.)
    }

    /// The plan of the child for the variables of `known`
    fn access(&self, statistics: &Statistics<'_>, known: &VariableTypes) -> ChildAccess {
        // The solutions of the statistics have only the variables from before the join
        let is_for_part = self
            .variables
            .iter()
            .any(|variable| has_value(known, variable) && !self.is_input(variable));
        if is_for_part {
            self.access_with(&statistics.without_sampler(), known)
        } else {
            self.access_with(statistics, known)
        }
    }

    fn is_input(&self, variable: &Variable) -> bool {
        self.inputs.contains(variable)
    }

    fn access_with(&self, statistics: &Statistics<'_>, known: &VariableTypes) -> ChildAccess {
        let key = self
            .variables
            .iter()
            .map(|variable| has_value(known, variable))
            .collect::<Vec<_>>();
        if let Some(access) = self.accesses.borrow().get(&key) {
            return access.clone();
        }
        let size = |pattern: &GraphPattern, types: &VariableTypes| {
            float(estimate_graph_pattern_size(statistics, pattern, types))
        };
        let pattern = Optimizer::reorder_joins(statistics, self.pattern.clone(), known);
        let size_of_pattern = size(&pattern, known);
        let read = estimate_cost(statistics, &pattern, known);
        let mut access = ChildAccess {
            pattern,
            read,
            size: size_of_pattern,
            rows: size_of_pattern * self.selectivity * self.matched(statistics, known),
        };
        if let Some((variable, constants)) = &self.constants {
            if known.get(variable).undef {
                let of_constants = constants
                    .iter()
                    .map(|constant| {
                        with_constant(&self.pattern, variable, constant).map(|p| size(&p, known))
                    })
                    .sum::<Option<f64>>();
                let values = GraphPattern::values(
                    vec![variable.clone()],
                    constants.iter().map(|c| vec![Some(c.clone())]).collect(),
                );
                let values_types = infer_graph_pattern_types(&values, known.clone());
                let inner =
                    Optimizer::reorder_joins(statistics, self.pattern.clone(), &values_types);
                let read_by_constant = of_constants
                    .unwrap_or_else(|| size(&inner, &values_types) * float(constants.len()));
                access.rows = access.rows.min(read_by_constant * self.selectivity);
                if cfg!(feature = "sep-0006")
                    && read_by_constant + (float(constants.len())) < access.read
                    && is_fit_for_for_loop_join(&inner, known, &values_types)
                {
                    #[cfg(feature = "sep-0006")]
                    {
                        access.pattern = GraphPattern::lateral(values, inner);
                    }
                    access.read = read_by_constant;
                    access.size = read_by_constant;
                }
            } else {
                access.rows = access.rows.min(access.read * 0.5);
            }
        }
        self.accesses.borrow_mut().insert(key, access.clone());
        access
    }
}

/// The quad pattern with a constant in place of a variable
pub(crate) fn with_constant(
    pattern: &GraphPattern,
    variable: &Variable,
    constant: &GroundTerm,
) -> Option<GraphPattern> {
    let GraphPattern::QuadPattern {
        subject,
        predicate,
        object,
        graph_name,
    } = pattern
    else {
        return None;
    };
    let term = |term: &GroundTermPattern| match term {
        GroundTermPattern::Variable(v) if v == variable => constant.clone().into(),
        other => other.clone(),
    };
    Some(GraphPattern::QuadPattern {
        subject: term(subject),
        predicate: match (predicate, constant) {
            (NamedNodePattern::Variable(v), GroundTerm::NamedNode(constant)) if v == variable => {
                constant.clone().into()
            }
            (predicate, _) => predicate.clone(),
        },
        object: term(object),
        graph_name: graph_name.clone(),
    })
}

/// A join of some of the children
struct JoinPlan {
    pattern: GraphPattern,
    types: VariableTypes,
    /// The count of its solutions
    rows: f64,
    /// The cost of the evaluation
    cost: f64,
    /// The count of the values of each of its variables
    values: HashMap<Variable, f64>,
    children: Vec<usize>,
    order: Rc<JoinOrder>,
}

/// The order of the joins of a part
#[derive(PartialEq)]
enum JoinOrder {
    Child(usize),
    /// A child for each solution of a part
    ForLoop(Rc<Self>, usize),
    /// Two parts, each on its own
    Hash(Rc<Self>, Rc<Self>),
}

impl JoinOrder {
    /// The children, each after one with which it has a variable in common if there is one
    fn children(&self) -> Vec<usize> {
        match self {
            Self::Child(child) => vec![*child],
            Self::ForLoop(first, child) => {
                let mut children = first.children();
                children.push(*child);
                children
            }
            Self::Hash(first, second) => {
                let mut children = first.children();
                children.extend(second.children());
                children
            }
        }
    }
}

/// The counts of the solutions of parts of the join, each from some of its solutions
#[derive(Default)]
struct JoinCounts {
    /// The solutions of a part, by its children in order
    rows: HashMap<Vec<usize>, f64>,
    /// What a child on its own reads
    whole: HashMap<usize, f64>,
    /// What a child reads for one solution of a part
    read: HashMap<(Vec<usize>, usize), f64>,
    /// The orders whose parts were counted
    orders: Vec<Rc<JoinOrder>>,
    /// The plan of a child with several patterns for the solutions of a part
    plans: HashMap<(Vec<usize>, usize), GraphPattern>,
}

/// The limit of the quads that are read for the counts of one part, for the cost of the best join
fn quads(cost: f64) -> usize {
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let quads = cost.clamp(20_000., 200_000.) as usize;
    quads
}

fn sorted(mut children: Vec<usize>) -> Vec<usize> {
    children.sort_unstable();
    children
}

/// A join of two parts
struct JoinStep<'a> {
    cost: f64,
    rows: f64,
    algorithm: JoinStepAlgorithm<'a>,
}

enum JoinStepAlgorithm<'a> {
    /// The second part, one child, for each solution of the first one
    ForLoop,
    Hash,
    /// By the values of a side on the first part and of a side on the second one
    Equality(&'a Expression, &'a Expression),
}

struct JoinPlanner<'a> {
    statistics: &'a Statistics<'a>,
    equalities: Vec<ComputedEquality<'a>>,
    filters: &'a [Expression],
    children: &'a [JoinChild],
    input_types: &'a VariableTypes,
    counts: RefCell<JoinCounts>,
}

impl<'a> JoinPlanner<'a> {
    fn child(&self, i: usize) -> JoinPlan {
        let child = &self.children[i];
        let access = child.access(self.statistics, self.input_types);
        let counts = self.counts.borrow();
        let rows = counts.rows.get(&vec![i]).copied().unwrap_or(access.rows);
        JoinPlan {
            pattern: access.pattern,
            types: child.types.clone(),
            rows,
            cost: counts.whole.get(&i).copied().unwrap_or(access.read),
            values: child.values(self.statistics, self.input_types, rows),
            children: vec![i],
            order: Rc::new(JoinOrder::Child(i)),
        }
    }

    /// The children `members` in parts without a variable or an equality in common, also not counting
    /// the variables `without` and then no equality
    fn components(&self, members: &[usize], without: &[&Variable]) -> Vec<Vec<usize>> {
        let mut components = Vec::<(Vec<usize>, HashSet<&Variable>)>::new();
        for member in members {
            let child = &self.children[*member];
            let variables = child
                .variables
                .iter()
                .filter(|variable| {
                    self.input_types.get(variable).undef
                        && child.types.get(variable) != VariableType::UNDEF
                        && !without.contains(variable)
                })
                .collect::<HashSet<_>>();
            let mut component = (vec![*member], variables);
            components.retain_mut(|(others, other_variables)| {
                let is_joined = !component.1.is_disjoint(other_variables);
                if is_joined {
                    component.0.append(others);
                    component.1.extend(other_variables.drain());
                }
                !is_joined
            });
            components.push(component);
        }
        let mut components = components
            .into_iter()
            .map(|(members, _)| members)
            .collect::<Vec<_>>();
        if without.is_empty() {
            // An equality joins the parts with the variables of its two sides
            let types_of = |component: &[usize]| {
                let mut types = self.input_types.clone();
                for child in component {
                    types.intersect_with(self.children[*child].types.clone());
                }
                types
            };
            while let Some((i, j)) = (0..components.len()).find_map(|i| {
                (i + 1..components.len())
                    .find(|j| {
                        let (a, b) = (types_of(&components[i]), types_of(&components[*j]));
                        self.equalities
                            .iter()
                            .any(|equality| equality.between(&a, &b).is_some())
                    })
                    .map(|j| (i, j))
            }) {
                let other = components.swap_remove(j);
                components[i].extend(other);
            }
        }
        // Of two orders with the same cost, it is the one of the query
        for component in &mut components {
            component.sort_unstable();
        }
        components.sort_unstable();
        components
    }

    /// The join of the children of one component with the least cost by the counts of its parts.
    ///
    /// An estimate may be wrong for any dataset. So the parts of the best join by the estimates are
    /// counted for some solutions, and the best join is looked for again with these counts in place
    /// of their estimates, until each part of the best join is counted. Then the same is done for the
    /// other joins, as long as this reads much less than the best join itself.
    fn plan(&self, members: &[usize]) -> JoinPlan {
        /// The most joins that are counted
        const JOINS: usize = 48;
        /// The part of the cost of the best join that the counts of the other ones may have
        const EXPLORED: f64 = 0.1;
        /// The cost of the other ones that are counted, in the one of the best join
        const OTHERS: f64 = 1_000.;

        let mut plans = self.plans(members);
        let Some(sampler) = self.statistics.sampler().filter(|_| {
            members.len() > 1 && (self.statistics.input().is_some() || self.input_types.is_empty())
        }) else {
            return plans.swap_remove(0);
        };
        // A part that is evaluated for each solution before it is evaluated at least for these
        let times = self.statistics.input().map_or(1., |input| float(input.len));
        // The plans of the joins again after a count, about one step for each pair of children from
        // each of them, are a part of what it costs
        let planned = members.len().pow(3);
        let mut explored = 0;
        for _ in 0..JOINS {
            let is_counted = |plan: &JoinPlan| self.counts.borrow().orders.contains(&plan.order);
            let is_best_counted = is_counted(&plans[0]);
            let allowed = plans[0].cost * times * EXPLORED;
            if is_best_counted && float(explored + planned) >= allowed {
                break;
            }
            let Some(next) = plans
                .iter()
                .find(|plan| !is_counted(plan) && plan.cost <= plans[0].cost * OTHERS)
            else {
                break;
            };
            let before = sampler.read();
            self.count(&next.order, quads(allowed));
            if is_best_counted {
                explored += sampler.read() - before + planned;
            }
            self.counts.borrow_mut().orders.push(Rc::clone(&next.order));
            plans = self.plans(members);
        }
        plans.swap_remove(0)
    }

    /// Counts the solutions of each part of a join. It is a few of these solutions and their count,
    /// `None` without a solution among the ones that were looked for.
    fn count(&self, order: &JoinOrder, limit: usize) -> Option<(SolutionSample, f64)> {
        let sampler = self.statistics.sampler()?;
        match order {
            JoinOrder::Child(i) => {
                let child = &self.children[*i];
                let access = child.access(self.statistics, self.input_types);
                // Without a variable that has a value before, it is the same for each of the solutions
                let input = self.statistics.input().map(|input| {
                    if child
                        .variables
                        .iter()
                        .any(|v| has_value(self.input_types, v))
                    {
                        *input
                    } else {
                        SolutionSample { len: 1, ..*input }
                    }
                });
                let found = sampler.solutions(
                    input.as_ref(),
                    &with_filters_pushed(&access.pattern, self.input_types),
                    limit,
                )?;
                let solutions = found.sample;
                let (size, read) = if found.is_whole {
                    (found.mean, found.read)
                } else {
                    let size = access.size.max(found.mean);
                    let read = access.read.max(found.read);
                    if found.is_cut {
                        (size, read)
                    } else {
                        // As much for each solution as for these ones
                        (size, read.max(size * found.read / found.mean.max(1.)))
                    }
                };
                self.counts.borrow_mut().whole.insert(*i, read);
                self.keep(&[], vec![*i], &solutions, size)
            }
            JoinOrder::ForLoop(first, child) => {
                let (solutions, rows) = self.count(first, limit)?;
                self.count_next(&first.children(), &solutions, rows, *child, limit)
            }
            JoinOrder::Hash(first, second) => {
                self.count(second, limit);
                let (mut solutions, mut rows) = self.count(first, limit)?;
                let mut children = first.children();
                let mut waiting = second.children();
                while !waiting.is_empty() {
                    let types = self.types_of(&children);
                    let next = waiting.iter().position(|i| {
                        has_common_variables(&types, &self.children[*i].types, self.input_types)
                    })?;
                    let next = waiting.remove(next);
                    (solutions, rows) =
                        self.count_next(&children, &solutions, rows, next, limit)?;
                    children.push(next);
                }
                Some((solutions, rows))
            }
        }
    }

    /// Counts the solutions of a child for some of the solutions of a part
    fn count_next(
        &self,
        part: &[usize],
        solutions: &SolutionSample,
        rows: f64,
        next: usize,
        limit: usize,
    ) -> Option<(SolutionSample, f64)> {
        let sampler = self.statistics.sampler()?;
        let child = &self.children[next];
        let types = self.types_of(part);
        let key = (sorted(part.to_vec()), next);
        let planned = self.counts.borrow().plans.get(&key).cloned();
        let pattern = if matches!(
            child.pattern,
            GraphPattern::QuadPattern { .. }
                | GraphPattern::Path { .. }
                | GraphPattern::Values { .. }
        ) {
            child.access(self.statistics, &types).pattern
        } else if let Some(planned) = planned {
            planned
        } else {
            let pattern = Optimizer::reorder_joins(
                &self.statistics.with_input(*solutions),
                child.pattern.clone(),
                &types,
            );
            self.counts
                .borrow_mut()
                .plans
                .insert(key.clone(), pattern.clone());
            pattern
        };
        if !is_fit_for_for_loop_join(&pattern, self.input_types, &types) {
            return None;
        }
        let of_one = 1. / float(solutions.len);
        let found = sampler.solutions(
            Some(solutions),
            &with_filters_pushed(&pattern, &types),
            limit,
        )?;
        let size = found.mean;
        let read = found.read;
        self.counts.borrow_mut().read.insert(key, read);
        let found = found.sample;
        let mut children = part.to_vec();
        children.push(next);
        if found.len == 0 {
            // Less than one for all of them
            self.insert_rows(children, rows * 0.5 * of_one);
            return None;
        }
        self.keep(part, children, &found, rows * size)
    }

    /// Counts the solutions that the filters on the variables of `children` keep, without the ones
    /// that are also on only the variables of `part`
    fn keep(
        &self,
        part: &[usize],
        children: Vec<usize>,
        solutions: &SolutionSample,
        size: f64,
    ) -> Option<(SolutionSample, f64)> {
        let sampler = self.statistics.sampler()?;
        let (before, types) = (self.types_of(part), self.types_of(&children));
        let mut kept = *solutions;
        let mut others = 1.;
        for filter in self.filters {
            if !are_all_expression_variables_bound(filter, &types)
                || !part.is_empty() && are_all_expression_variables_bound(filter, &before)
            {
                continue;
            }
            if filter.has_exists() {
                others *= selectivity(filter);
            } else {
                kept = sampler.filtered(&kept, filter)?;
            }
        }
        let rows = if solutions.len == 0 {
            size
        } else {
            size * float(kept.len).max(0.5) / float(solutions.len) * others
        };
        self.insert_rows(children, rows);
        (kept.len > 0).then(|| (sampler.few(&kept), rows))
    }

    /// Of several counts of one part it is the most: a term with very many solutions is in only some
    /// of the samples
    fn insert_rows(&self, children: Vec<usize>, rows: f64) {
        let mut counts = self.counts.borrow_mut();
        let known = counts.rows.entry(sorted(children)).or_insert(rows);
        *known = known.max(rows);
    }

    fn types_of(&self, children: &[usize]) -> VariableTypes {
        let mut types = self.input_types.clone();
        for child in children {
            types.intersect_with(self.children[*child].types.clone());
        }
        types
    }

    /// Joins of the children of one component, the one with the least cost first
    fn plans(&self, members: &[usize]) -> Vec<JoinPlan> {
        /// The most children of a join for which its halves are tried
        const CHILDREN: usize = 32;
        /// The most splits in halves that are tried
        const SPLITS: usize = 4;

        let mut plans = self.plans_as_one(members);
        if self.statistics.is_empty() || members.len() > CHILDREN {
            return plans;
        }
        // Two halves with only one or two variables in common: each is joined on its own before
        let mut variables = Vec::<(&Variable, usize)>::new();
        for member in members {
            for variable in &self.children[*member].variables {
                if let Some((_, count)) = variables.iter_mut().find(|(v, _)| *v == variable) {
                    *count += 1;
                } else if self.input_types.get(variable).undef {
                    variables.push((variable, 1));
                }
            }
        }
        let variables = variables
            .into_iter()
            .filter(|(_, count)| *count > 1)
            .map(|(variable, _)| variable)
            .collect::<Vec<_>>();
        let is_split =
            |halves: &[Vec<usize>]| halves.iter().filter(|half| half.len() > 1).count() > 1;
        let mut splits = Vec::new();
        let mut others = Vec::new();
        for variable in &variables {
            let halves = self.components(members, &[variable]);
            if is_split(&halves) {
                splits.push(halves);
            } else {
                others.push(*variable);
            }
        }
        for (i, first) in others.iter().enumerate() {
            for second in &others[i + 1..] {
                let halves = self.components(members, &[first, second]);
                if is_split(&halves) {
                    splits.push(halves);
                }
            }
        }
        // The halves of the most similar sizes are the ones that are the most work after each other
        splits.sort_by_key(|halves| {
            let mut sizes = halves.iter().map(Vec::len).collect::<Vec<_>>();
            sizes.sort_unstable();
            sizes.pop()
        });
        for halves in splits.into_iter().take(SPLITS) {
            let mut halves = halves
                .iter()
                .map(|half| self.plans_as_one(half).swap_remove(0))
                .collect::<Vec<_>>();
            halves.sort_by(|a, b| b.rows.total_cmp(&a.rows));
            let mut plan = halves.pop().unwrap();
            while let Some(half) = halves.pop() {
                let Some(step) = self.step(&plan, &half) else {
                    plan.cost = f64::INFINITY;
                    break;
                };
                plan = self.join(plan, half, &step);
            }
            plans.push(plan);
        }
        plans.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        plans
    }

    /// Joins of children, of always the two parts with the least cost and of one child after the
    /// other from each of a few of the smallest children, the one with the least cost first
    fn plans_as_one(&self, members: &[usize]) -> Vec<JoinPlan> {
        /// The most children from which an order is tried
        const ENTRIES: usize = 16;

        let size = |i: &usize| {
            self.children[*i]
                .access(self.statistics, self.input_types)
                .rows
        };
        let mut entries = members.to_vec();
        entries.sort_by(|a, b| size(a).total_cmp(&size(b)));
        if self.statistics.is_empty() {
            let plan = self.one_after_the_other(entries[0], members);
            if plan.cost.is_finite() {
                return vec![plan];
            }
        }
        let mut plans = [true, false]
            .into_iter()
            .map(|with_equalities| self.by_pairs(members, with_equalities))
            .chain(
                entries
                    .iter()
                    .take(ENTRIES)
                    .map(|entry| self.one_after_the_other(*entry, members)),
            )
            .collect::<Vec<_>>();
        plans.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        plans
    }

    /// The join of the children `members`, one after the other from `entry`
    fn one_after_the_other(&self, entry: usize, members: &[usize]) -> JoinPlan {
        let mut plan = self.child(entry);
        let mut waiting = members
            .iter()
            .filter(|i| **i != entry)
            .map(|i| self.child(*i))
            .collect::<Vec<_>>();
        while let Some((next, step)) = waiting
            .iter()
            .enumerate()
            .filter_map(|(i, other)| Some((i, self.step(&plan, other)?)))
            .min_by(|(_, a), (_, b)| (a.cost + a.rows).total_cmp(&(b.cost + b.rows)))
        {
            plan = self.join(plan, waiting.remove(next), &step);
        }
        if !waiting.is_empty() {
            plan.cost = f64::INFINITY; // Not a join of all of them
        }
        plan
    }

    /// The join of the children `members`, always of the two parts with the least cost, by an
    /// equality of a filter from the start or only between parts without a variable in common left
    fn by_pairs(&self, members: &[usize], with_equalities: bool) -> JoinPlan {
        /// More than the cost of any join
        const LATER: f64 = 1e100;

        let mut parts = members.iter().map(|i| self.child(*i)).collect::<Vec<_>>();
        // What a join of a part adds to its cost: the one of a child is only a cost of the join
        let before = |part: &JoinPlan| {
            if part.children.len() > 1 {
                part.cost
            } else {
                0.
            }
        };
        let step = |parts: &[JoinPlan], a: usize, b: usize| {
            let step = self.step(&parts[a], &parts[b])?;
            let mut added = step.cost - before(&parts[a]) - before(&parts[b]) + step.rows;
            if !with_equalities && matches!(step.algorithm, JoinStepAlgorithm::Equality(..)) {
                added += LATER;
            }
            Some((added, step))
        };
        let mut steps = Vec::new();
        for a in 0..parts.len() {
            for b in 0..parts.len() {
                if a != b {
                    if let Some((added, step)) = step(&parts, a, b) {
                        steps.push((added, step, parts_of(&parts[a]), parts_of(&parts[b])));
                    }
                }
            }
        }
        while let Some(best) = steps
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))
            .map(|(i, _)| i)
        {
            let (_, best, first, second) = steps.swap_remove(best);
            let mut take = |children: &[usize]| {
                let i = parts.iter().position(|p| p.children == children).unwrap();
                parts.swap_remove(i)
            };
            let (first_part, second_part) = (take(&first), take(&second));
            steps.retain(|(_, _, a, b)| {
                ![a, b]
                    .into_iter()
                    .any(|part| *part == first || *part == second)
            });
            parts.push(self.join(first_part, second_part, &best));
            let new = parts.len() - 1;
            for other in 0..new {
                for (a, b) in [(new, other), (other, new)] {
                    if let Some((added, step)) = step(&parts, a, b) {
                        steps.push((added, step, parts_of(&parts[a]), parts_of(&parts[b])));
                    }
                }
            }
        }
        // The parts without a variable in common left: each solution of one with each of the other
        while parts.len() > 1 {
            let (first, second) = (parts.pop().unwrap(), parts.pop().unwrap());
            let rows = first.rows * second.rows;
            let step = JoinStep {
                cost: first.cost + second.cost + rows,
                rows,
                algorithm: JoinStepAlgorithm::Hash,
            };
            parts.push(self.join(first, second, &step));
        }
        parts.pop().unwrap()
    }

    /// The best join of two parts with a variable or an equality in common
    fn step(&self, first: &JoinPlan, second: &JoinPlan) -> Option<JoinStep<'a>> {
        /// The cost of a solution in the table of a hash join, to a look up in an index
        const HASHED: f64 = 0.5;
        /// The part of the solutions with one value of an expression
        const EQUAL: f64 = 0.001;
        /// The most pairs of values of the query
        const VALUES: f64 = 1_000.;

        let keys = join_key_variables(&first.types, &second.types, self.input_types);
        let equality = self
            .equalities
            .iter()
            .find_map(|equality| equality.between(&first.types, &second.types));
        // A variable may also have a value in only some of the solutions of a part, as in a `UNION`
        let is_common = has_common_variables(&first.types, &second.types, self.input_types);
        if !is_common && equality.is_none() {
            // Each of a few values of the query with each other one: a next part may have both
            let is_values = |part: &JoinPlan| matches!(part.pattern, GraphPattern::Values { .. });
            let rows = first.rows * second.rows;
            return (is_values(first) && is_values(second) && rows <= VALUES).then_some(JoinStep {
                cost: first.cost + second.cost + rows,
                rows,
                algorithm: JoinStepAlgorithm::Hash,
            });
        }
        let kept = if equality.is_some() { EQUAL } else { 1. };
        let counts = self.counts.borrow();
        let counted = counts
            .rows
            .get(&sorted([&*first.children, &*second.children].concat()))
            .copied();
        // The most values of a variable of the two parts are the parts of the solutions of the other
        let mut parts = keys
            .iter()
            .map(|key| {
                let of = |part: &JoinPlan| part.values.get(key).copied().unwrap_or(1.);
                of(first).max(of(second))
            })
            .collect::<Vec<_>>();
        parts.sort_by(|a, b| b.total_cmp(a));
        let joined =
            parts
                .into_iter()
                .enumerate()
                .fold(first.rows * second.rows, |rows, (i, part)| {
                    // The values of several variables depend on each other
                    rows / if i == 0 { part } else { part.sqrt() }
                });
        let mut steps = Vec::new();
        #[cfg(feature = "sep-0006")]
        if let ([child], true) = (second.children.as_slice(), is_common) {
            let access = self.children[*child].access(self.statistics, &first.types);
            if is_fit_for_for_loop_join(&access.pattern, self.input_types, &first.types) {
                let read = counts
                    .read
                    .get(&(sorted(first.children.clone()), *child))
                    .copied()
                    .unwrap_or(access.read);
                steps.push(JoinStep {
                    cost: first.cost + first.rows * (1. + read),
                    rows: counted.unwrap_or(first.rows * access.rows * kept),
                    algorithm: JoinStepAlgorithm::ForLoop,
                });
                if self.statistics.is_empty() {
                    return steps.pop();
                }
            }
        }
        let read = first.cost + second.cost + HASHED * (first.rows + second.rows);
        if is_common {
            // Without a key it is each solution of a part with each one of the other
            steps.push(JoinStep {
                cost: read + joined,
                rows: counted.unwrap_or(joined * kept),
                algorithm: JoinStepAlgorithm::Hash,
            });
        }
        if let Some((a, b)) = equality {
            steps.push(JoinStep {
                cost: read + HASHED * (first.rows + second.rows) + joined * kept,
                rows: counted.unwrap_or(joined * kept),
                algorithm: JoinStepAlgorithm::Equality(a, b),
            });
        }
        steps
            .into_iter()
            .min_by(|a, b| (a.cost + a.rows).total_cmp(&(b.cost + b.rows)))
    }

    fn join(&self, first: JoinPlan, second: JoinPlan, step: &JoinStep<'_>) -> JoinPlan {
        let mut keys = join_key_variables(&first.types, &second.types, self.input_types);
        let order = Rc::new(match step.algorithm {
            JoinStepAlgorithm::ForLoop => JoinOrder::ForLoop(first.order, second.children[0]),
            JoinStepAlgorithm::Hash | JoinStepAlgorithm::Equality(..) => {
                JoinOrder::Hash(first.order, second.order)
            }
        });
        let pattern = match step.algorithm {
            JoinStepAlgorithm::ForLoop => {
                #[cfg(not(feature = "sep-0006"))]
                unreachable!("a for loop join is a feature");
                #[cfg(feature = "sep-0006")]
                {
                    let child = second.children[0];
                    let planned = self
                        .counts
                        .borrow()
                        .plans
                        .get(&(sorted(first.children.clone()), child))
                        .cloned();
                    GraphPattern::lateral(
                        first.pattern,
                        planned.unwrap_or_else(|| {
                            self.children[child]
                                .access(self.statistics, &first.types)
                                .pattern
                        }),
                    )
                }
            }
            JoinStepAlgorithm::Hash => {
                // The table is the one of the part with the least solutions
                let (build, probe) = if first.rows <= second.rows {
                    (first.pattern, second.pattern)
                } else {
                    (second.pattern, first.pattern)
                };
                GraphPattern::join(
                    build,
                    probe,
                    JoinAlgorithm::HashBuildLeftProbeRight { keys },
                )
            }
            JoinStepAlgorithm::Equality(a, b) => {
                static COUNT: AtomicU64 = AtomicU64::new(0);
                // No variable of a query has a space in its name
                let key = Variable::new_unchecked(format!(
                    "equality key {}",
                    COUNT.fetch_add(1, Ordering::Relaxed)
                ));
                keys.push(key.clone());
                let first_pattern =
                    GraphPattern::extend(first.pattern, key.clone(), ComputedEquality::key(a));
                let second_pattern =
                    GraphPattern::extend(second.pattern, key, ComputedEquality::key(b));
                let (build, probe) = if first.rows <= second.rows {
                    (first_pattern, second_pattern)
                } else {
                    (second_pattern, first_pattern)
                };
                GraphPattern::join(
                    build,
                    probe,
                    JoinAlgorithm::HashBuildLeftProbeRight { keys },
                )
            }
        };
        let mut types = first.types;
        types.intersect_with(second.types);
        let mut values = first.values;
        for (variable, count) in second.values {
            let known = values.entry(variable).or_insert(count);
            *known = known.min(count);
        }
        for count in values.values_mut() {
            *count = count.min(step.rows).max(1.);
        }
        let mut children = first.children;
        children.extend(second.children);
        JoinPlan {
            pattern,
            types,
            rows: step.rows,
            cost: step.cost,
            values,
            children,
            order,
        }
    }
}

fn parts_of(plan: &JoinPlan) -> Vec<usize> {
    plan.children.clone()
}

fn is_fit_for_for_loop_join(
    pattern: &GraphPattern,
    global_input_types: &VariableTypes,
    entry_types: &VariableTypes,
) -> bool {
    // TODO: think more about it
    match pattern {
        GraphPattern::Values { .. }
        | GraphPattern::QuadPattern { .. }
        | GraphPattern::Path { .. }
        | GraphPattern::Graph { .. } => true,
        #[cfg(feature = "sep-0006")]
        GraphPattern::Lateral { left, right } => {
            is_fit_for_for_loop_join(left, global_input_types, entry_types)
                && is_fit_for_for_loop_join(right, global_input_types, entry_types)
        }
        GraphPattern::LeftJoin {
            left,
            right,
            expression,
            ..
        } => {
            // The right side is evaluated for the entry too
            if !is_fit_for_for_loop_join(left, global_input_types, entry_types)
                || !is_fit_for_for_loop_join(right, global_input_types, entry_types)
            {
                return false;
            }

            // It is not ok to transform into for loop join if right binds a variable also bound by the entry part of the for loop join
            let mut left_types = infer_graph_pattern_types(left, global_input_types.clone());
            // Keep the global input types for expressions such as BIND(?input AS ?output).
            // Only check variables used by right: other global input bindings pass through unchanged.
            let right_types = infer_graph_pattern_types(right, global_input_types.clone());
            let mut has_conflicting_variable = false;
            right.lookup_used_variables(&mut |variable| {
                has_conflicting_variable |= right_types.get(variable) != VariableType::UNDEF
                    && left_types.get(variable).undef
                    && entry_types.get(variable) != VariableType::UNDEF;
            });
            if has_conflicting_variable {
                return false;
            }

            // We don't forget the final expression
            left_types.intersect_with(right_types);
            is_expression_fit_for_for_loop_join(expression, &left_types, entry_types)
        }
        GraphPattern::Union { inner } => inner
            .iter()
            .all(|i| is_fit_for_for_loop_join(i, global_input_types, entry_types)),
        // Both sides are evaluated for the entry
        GraphPattern::Join { left, right, .. } => {
            is_fit_for_for_loop_join(left, global_input_types, entry_types)
                && is_fit_for_for_loop_join(right, global_input_types, entry_types)
        }
        GraphPattern::Filter { inner, expression } => {
            is_fit_for_for_loop_join(inner, global_input_types, entry_types)
                && is_expression_fit_for_for_loop_join(
                    expression,
                    &infer_graph_pattern_types(inner, global_input_types.clone()),
                    entry_types,
                )
        }
        GraphPattern::Extend {
            inner,
            expression,
            variable,
        } => {
            is_fit_for_for_loop_join(inner, global_input_types, entry_types)
                && entry_types.get(variable) == VariableType::UNDEF
                && is_expression_fit_for_for_loop_join(
                    expression,
                    &infer_graph_pattern_types(inner, global_input_types.clone()),
                    entry_types,
                )
        }
        GraphPattern::Minus { .. }
        | GraphPattern::Service { .. }
        | GraphPattern::OrderBy { .. }
        | GraphPattern::Distinct { .. }
        | GraphPattern::Reduced { .. }
        | GraphPattern::Slice { .. }
        | GraphPattern::Project { .. }
        | GraphPattern::Group { .. } => false,
    }
}

fn are_all_expression_variables_bound(
    expression: &Expression,
    variable_types: &VariableTypes,
) -> bool {
    expression
        .used_variables()
        .into_iter()
        .all(|v| !variable_types.get(v).undef)
}

/// If the value of the expression on a solution of two parts is the one on the solution of the first
/// part: this one has the value of each variable, or the other one has none.
///
/// An `EXISTS` costs more than a join, and so it stays after the joins if a variable has no value.
fn is_decided_by(expression: &Expression, part: &VariableTypes, other: &VariableTypes) -> bool {
    if are_all_expression_variables_bound(expression, part) {
        return true;
    }
    if expression.has_exists() {
        return false;
    }
    let mut variables = HashSet::new();
    expression.collect_inputs(&mut variables);
    variables
        .into_iter()
        .all(|v| !part.get(v).undef || other.get(v) == VariableType::UNDEF)
}

fn are_no_expression_variables_bound(
    expression: &Expression,
    variable_types: &VariableTypes,
) -> bool {
    expression
        .used_variables()
        .into_iter()
        .all(|v| variable_types.get(v) == VariableType::UNDEF)
}

fn is_expression_fit_for_for_loop_join(
    expression: &Expression,
    input_types: &VariableTypes,
    entry_types: &VariableTypes,
) -> bool {
    match expression {
        Expression::NamedNode(_) | Expression::Literal(_) => true,
        Expression::Variable(v) | Expression::Bound(v) => {
            !input_types.get(v).undef || entry_types.get(v) == VariableType::UNDEF
        }
        Expression::Or(inner)
        | Expression::And(inner)
        | Expression::Coalesce(inner)
        | Expression::FunctionCall(_, inner) => inner
            .iter()
            .all(|e| is_expression_fit_for_for_loop_join(e, input_types, entry_types)),
        Expression::Equal(a, b)
        | Expression::SameTerm(a, b)
        | Expression::Greater(a, b)
        | Expression::GreaterOrEqual(a, b)
        | Expression::Less(a, b)
        | Expression::LessOrEqual(a, b)
        | Expression::Add(a, b)
        | Expression::Subtract(a, b)
        | Expression::Multiply(a, b)
        | Expression::Divide(a, b) => {
            is_expression_fit_for_for_loop_join(a, input_types, entry_types)
                && is_expression_fit_for_for_loop_join(b, input_types, entry_types)
        }
        Expression::UnaryPlus(e) | Expression::UnaryMinus(e) | Expression::Not(e) => {
            is_expression_fit_for_for_loop_join(e, input_types, entry_types)
        }
        Expression::If(a, b, c) => {
            is_expression_fit_for_for_loop_join(a, input_types, entry_types)
                && is_expression_fit_for_for_loop_join(b, input_types, entry_types)
                && is_expression_fit_for_for_loop_join(c, input_types, entry_types)
        }
        Expression::Exists(inner) => {
            // Without a value in the solution of the filter, a variable of the pattern has none there
            let mut is_fit = true;
            inner.lookup_used_variables(&mut |v| {
                is_fit &= !input_types.get(v).undef || entry_types.get(v) == VariableType::UNDEF;
            });
            is_fit && is_fit_for_for_loop_join(inner, input_types, entry_types)
        }
    }
}

/// If a solution of each side may have a value of the same variable
fn has_common_variables(
    left: &VariableTypes,
    right: &VariableTypes,
    input_types: &VariableTypes,
) -> bool {
    left.iter().any(|(variable, left_type)| {
        *left_type != VariableType::UNDEF
            && right.get(variable) != VariableType::UNDEF
            && input_types.get(variable).undef
    })
}

fn join_key_variables(
    left: &VariableTypes,
    right: &VariableTypes,
    input_types: &VariableTypes,
) -> Vec<Variable> {
    left.iter()
        .filter(|(variable, left_type)| {
            !left_type.undef && !right.get(variable).undef && input_types.get(variable).undef
        })
        .map(|(variable, _)| variable.clone())
        .collect()
}

fn estimate_graph_pattern_size(
    statistics: &Statistics<'_>,
    pattern: &GraphPattern,
    input_types: &VariableTypes,
) -> usize {
    if let Some((rows, _)) = statistics.planned(pattern, input_types) {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let rows = rows.ceil() as usize;
        return rows;
    }
    match pattern {
        GraphPattern::Values {
            variables,
            bindings,
        } => {
            if variables.iter().any(|v| has_value(input_types, v)) {
                min(bindings.len(), 1)
            } else {
                bindings.len()
            }
        }
        GraphPattern::QuadPattern {
            subject,
            predicate,
            object,
            graph_name,
        } => estimate_triple_pattern_size(
            statistics,
            &QuadPatternConstants::new(subject, predicate, object, graph_name.is_some()),
            is_term_pattern_bound(subject, input_types),
            is_named_node_pattern_bound(predicate, input_types),
            is_term_pattern_bound(object, input_types),
        ),
        GraphPattern::Path {
            subject,
            path,
            object,
            graph_name,
        } => {
            let start_bound = is_term_pattern_bound(subject, input_types);
            let end_bound = is_term_pattern_bound(object, input_types);
            if let Some(known) = statistics.get_path(&PathConstants::new(
                subject,
                path,
                object,
                graph_name.is_some(),
            )) {
                return known_size(
                    known,
                    start_bound && constant(subject).is_none(),
                    end_bound && constant(object).is_none(),
                    UNCOUNTED_PATHS,
                );
            }
            let no_statistics = Statistics::default();
            estimate_path_size(
                // The length of a path without an end has no statistics: each of its steps is then an
                // estimate too, to compare only paths of one scale
                if has_closure(path) {
                    &no_statistics
                } else {
                    statistics
                },
                &PathEnd {
                    constant: constant(subject),
                    bound: is_term_pattern_bound(subject, input_types),
                },
                path,
                &PathEnd {
                    constant: constant(object),
                    bound: is_term_pattern_bound(object, input_types),
                },
                graph_name.is_some(),
            )
        }
        GraphPattern::Graph { graph_name } => {
            if is_named_node_pattern_bound(graph_name, input_types) {
                100
            } else {
                1
            }
        }
        GraphPattern::Join {
            left,
            right,
            algorithm,
        } => estimate_join_cost(statistics, left, right, algorithm, input_types),
        GraphPattern::LeftJoin {
            left,
            right,
            algorithm,
            ..
        } => match algorithm {
            LeftJoinAlgorithm::HashBuildRightProbeLeft { keys } => {
                let left_size = estimate_graph_pattern_size(statistics, left, input_types);
                max(
                    left_size,
                    left_size
                        .saturating_mul(estimate_graph_pattern_size(
                            statistics,
                            right,
                            &infer_graph_pattern_types(right, input_types.clone()),
                        ))
                        .saturating_div(1_000_usize.saturating_pow(keys.len().try_into().unwrap())),
                )
            }
        },
        #[cfg(feature = "sep-0006")]
        GraphPattern::Lateral { left, right } => estimate_lateral_cost(
            statistics,
            left,
            &infer_graph_pattern_types(left, input_types.clone()),
            right,
            input_types,
        ),
        GraphPattern::Union { inner } => inner
            .iter()
            .map(|inner| estimate_graph_pattern_size(statistics, inner, input_types))
            .fold(0, usize::saturating_add),
        GraphPattern::Minus { left, .. } => {
            estimate_graph_pattern_size(statistics, left, input_types)
        }
        GraphPattern::Filter { inner, expression } => {
            let size = estimate_graph_pattern_size(statistics, inner, input_types);
            let kept = selectivity(expression);
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let kept = (float(size) * kept) as usize;
            kept.max(min(size, 1))
        }
        GraphPattern::Extend { inner, .. }
        | GraphPattern::OrderBy { inner, .. }
        | GraphPattern::Project { inner, .. }
        | GraphPattern::Distinct { inner, .. }
        | GraphPattern::Reduced { inner, .. }
        | GraphPattern::Group { inner, .. }
        | GraphPattern::Service { inner, .. } => {
            estimate_graph_pattern_size(statistics, inner, input_types)
        }
        GraphPattern::Slice {
            inner,
            start,
            length,
        } => {
            let inner =
                estimate_graph_pattern_size(statistics, inner, input_types).saturating_sub(*start);
            if let Some(length) = length {
                min(inner, *length)
            } else {
                inner
            }
        }
    }
}

fn estimate_join_cost(
    statistics: &Statistics<'_>,
    left: &GraphPattern,
    right: &GraphPattern,
    algorithm: &JoinAlgorithm,
    input_types: &VariableTypes,
) -> usize {
    match algorithm {
        JoinAlgorithm::HashBuildLeftProbeRight { keys } => {
            estimate_graph_pattern_size(statistics, left, input_types)
                .saturating_mul(estimate_graph_pattern_size(statistics, right, input_types))
                .saturating_div(1_000_usize.saturating_pow(keys.len().try_into().unwrap()))
        }
    }
}

fn estimate_lateral_cost(
    statistics: &Statistics<'_>,
    left: &GraphPattern,
    left_types: &VariableTypes,
    right: &GraphPattern,
    input_types: &VariableTypes,
) -> usize {
    estimate_graph_pattern_size(statistics, left, input_types)
        .saturating_mul(estimate_graph_pattern_size(statistics, right, left_types))
}

fn estimate_triple_pattern_size(
    statistics: &Statistics<'_>,
    constants: &QuadPatternConstants,
    subject_bound: bool,
    predicate_bound: bool,
    object_bound: bool,
) -> usize {
    let mut size: usize = match (subject_bound, predicate_bound, object_bound) {
        (true, true, true) => 1,
        (true, true, false) => 10,
        (true, false, true) => 2,
        (false, true, true) => 1_000,
        (true, false, false) => 100,
        (false, false, false) => 1_000_000_000,
        (false, true, false) => 1_000_000,
        (false, false, true) => 10_000,
    };
    if constants
        .predicate
        .as_ref()
        .is_some_and(|predicate| *predicate == rdf::TYPE)
    {
        size = size.saturating_add(1);
    }
    let Some(known) = statistics.get(constants) else {
        return size;
    };
    known_size(
        known,
        subject_bound && constants.subject.is_none(),
        object_bound && constants.object.is_none(),
        size.max(COUNTED_QUADS),
    )
}

/// The size of the solutions of a pattern with statistics, `uncounted` for more than were counted.
///
/// A variable with a value takes one of the subjects or of the objects.
fn known_size(
    known: QuadPatternStatistics,
    subject_value: bool,
    object_value: bool,
    uncounted: usize,
) -> usize {
    match (subject_value, object_value) {
        (false, false) => known.size.unwrap_or(uncounted),
        (true, false) => known.per_subject_of_quad,
        (false, true) => known.per_object_of_quad,
        (true, true) => min(known.per_subject, known.per_object).min(1),
    }
}

/// Whether the pattern matches each quad: a quad pattern without a bound term
fn is_any_quad(pattern: &GraphPattern, input_types: &VariableTypes) -> bool {
    match pattern {
        GraphPattern::QuadPattern {
            subject,
            predicate,
            object,
            ..
        } => {
            !is_term_pattern_bound(subject, input_types)
                && !is_named_node_pattern_bound(predicate, input_types)
                && !is_term_pattern_bound(object, input_types)
        }
        GraphPattern::Filter { inner, .. } => is_any_quad(inner, input_types),
        _ => false,
    }
}

/// Whether a property path has a part of any length
pub(crate) fn has_closure(path: &PropertyPathExpression) -> bool {
    match path {
        PropertyPathExpression::NamedNode(_) | PropertyPathExpression::NegatedPropertySet(_) => {
            false
        }
        PropertyPathExpression::ZeroOrMore(_) | PropertyPathExpression::OneOrMore(_) => true,
        PropertyPathExpression::Reverse(p) | PropertyPathExpression::ZeroOrOne(p) => has_closure(p),
        PropertyPathExpression::Sequence(a, b) | PropertyPathExpression::Alternative(a, b) => {
            has_closure(a) || has_closure(b)
        }
    }
}

/// An end of a property path: its constant, and whether it has a value
struct PathEnd {
    constant: Option<GroundTermPattern>,
    bound: bool,
}

impl PathEnd {
    /// The end between two parts of a path
    fn between(bound: bool) -> Self {
        Self {
            constant: None,
            bound,
        }
    }
}

fn estimate_path_size(
    statistics: &Statistics<'_>,
    start: &PathEnd,
    path: &PropertyPathExpression,
    end: &PathEnd,
    named_graph: bool,
) -> usize {
    let step = |predicate: Option<&NamedNode>| {
        estimate_triple_pattern_size(
            statistics,
            &QuadPatternConstants {
                subject: start.constant.clone(),
                predicate: predicate.cloned(),
                object: end.constant.clone(),
                named_graph,
            },
            start.bound,
            predicate.is_some(),
            end.bound,
        )
    };
    match path {
        PropertyPathExpression::NamedNode(predicate) => step(Some(predicate)),
        PropertyPathExpression::Reverse(p) => {
            estimate_path_size(statistics, end, p, start, named_graph)
        }
        PropertyPathExpression::Sequence(a, b) => {
            // We do a for loop join in the best direction
            min(
                estimate_path_size(statistics, start, a, &PathEnd::between(false), named_graph)
                    .saturating_mul(estimate_path_size(
                        statistics,
                        &PathEnd::between(true),
                        b,
                        end,
                        named_graph,
                    )),
                estimate_path_size(statistics, &PathEnd::between(false), b, end, named_graph)
                    .saturating_mul(estimate_path_size(
                        statistics,
                        start,
                        a,
                        &PathEnd::between(true),
                        named_graph,
                    )),
            )
        }
        PropertyPathExpression::Alternative(a, b) => {
            estimate_path_size(statistics, start, a, end, named_graph)
                .saturating_add(estimate_path_size(statistics, start, b, end, named_graph))
        }
        PropertyPathExpression::ZeroOrMore(p) => {
            if start.bound && end.bound {
                1
            } else if start.bound || end.bound {
                estimate_path_size(statistics, start, p, end, named_graph).saturating_mul(1000)
            } else {
                1_000_000_000
            }
        }
        PropertyPathExpression::OneOrMore(p) => {
            if start.bound && end.bound {
                1
            } else {
                estimate_path_size(statistics, start, p, end, named_graph).saturating_mul(1000)
            }
        }
        PropertyPathExpression::ZeroOrOne(p) => {
            if start.bound && end.bound {
                1
            } else if start.bound || end.bound {
                estimate_path_size(statistics, start, p, end, named_graph)
            } else {
                1_000_000_000
            }
        }
        PropertyPathExpression::NegatedPropertySet(_) => step(None),
    }
}

/// Whether a variable is taken to have a value for the size of a pattern: also when it may have none,
/// like the one of an `OPTIONAL`
fn has_value(types: &VariableTypes, variable: &Variable) -> bool {
    types.get(variable) != VariableType::UNDEF
}

fn is_term_pattern_bound(pattern: &GroundTermPattern, input_types: &VariableTypes) -> bool {
    match pattern {
        GroundTermPattern::NamedNode(_) | GroundTermPattern::Literal(_) => true,
        GroundTermPattern::Variable(v) => has_value(input_types, v),
        #[cfg(feature = "sparql-12")]
        GroundTermPattern::Triple(t) => {
            is_term_pattern_bound(&t.subject, input_types)
                && is_named_node_pattern_bound(&t.predicate, input_types)
                && is_term_pattern_bound(&t.object, input_types)
        }
    }
}

fn is_named_node_pattern_bound(pattern: &NamedNodePattern, input_types: &VariableTypes) -> bool {
    match pattern {
        NamedNodePattern::NamedNode(_) => true,
        NamedNodePattern::Variable(v) => has_value(input_types, v),
    }
}
