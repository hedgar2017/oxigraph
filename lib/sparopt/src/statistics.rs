use crate::algebra::GraphPattern;
use oxrdf::NamedNode;
use spargebra::algebra::PropertyPathExpression;
use spargebra::term::{GroundTermPattern, NamedNodePattern};
use std::collections::{HashMap, HashSet};

/// The constants of a quad pattern: its subject, its predicate and its object, `None` for a variable,
/// and whether it is on named graphs
#[derive(Eq, PartialEq, Debug, Clone, Hash)]
pub struct QuadPatternConstants {
    pub subject: Option<GroundTermPattern>,
    pub predicate: Option<NamedNode>,
    pub object: Option<GroundTermPattern>,
    pub named_graph: bool,
}

impl QuadPatternConstants {
    pub(crate) fn new(
        subject: &GroundTermPattern,
        predicate: &NamedNodePattern,
        object: &GroundTermPattern,
        named_graph: bool,
    ) -> Self {
        Self {
            subject: constant(subject),
            predicate: match predicate {
                NamedNodePattern::NamedNode(predicate) => Some(predicate.clone()),
                NamedNodePattern::Variable(_) => None,
            },
            object: constant(object),
            named_graph,
        }
    }
}

pub(crate) fn constant(term: &GroundTermPattern) -> Option<GroundTermPattern> {
    match term {
        GroundTermPattern::NamedNode(_) | GroundTermPattern::Literal(_) => Some(term.clone()),
        _ => None,
    }
}

/// The sizes of the solutions of a quad pattern
#[derive(Eq, PartialEq, Debug, Clone, Copy)]
pub struct QuadPatternStatistics {
    /// The count of the quads, `None` for more quads than were counted
    pub size: Option<usize>,
    /// The mean count of the quads of one of the subjects
    pub per_subject: usize,
    /// The mean count of the quads of one of the objects
    pub per_object: usize,
}

/// The statistics of the quad patterns of a query in its dataset, by their constants
///
/// Without the ones of a quad pattern the optimizer takes an estimate that is the same for each dataset.
#[derive(Debug, Clone, Default)]
pub struct Statistics {
    patterns: HashMap<QuadPatternConstants, QuadPatternStatistics>,
}

impl Statistics {
    pub fn insert(&mut self, pattern: QuadPatternConstants, statistics: QuadPatternStatistics) {
        self.patterns.insert(pattern, statistics);
    }

    pub(crate) fn get(&self, pattern: &QuadPatternConstants) -> Option<QuadPatternStatistics> {
        self.patterns.get(pattern).copied()
    }

    /// The quad patterns of `pattern` whose statistics the optimizer takes
    pub fn patterns_of(pattern: &GraphPattern) -> HashSet<QuadPatternConstants> {
        let mut patterns = HashSet::new();
        add_pattern(pattern, &mut patterns);
        patterns
    }
}

fn add_pattern(pattern: &GraphPattern, patterns: &mut HashSet<QuadPatternConstants>) {
    match pattern {
        GraphPattern::QuadPattern {
            subject,
            predicate,
            object,
            graph_name,
        } => {
            patterns.insert(QuadPatternConstants::new(
                subject,
                predicate,
                object,
                graph_name.is_some(),
            ));
        }
        GraphPattern::Path {
            subject,
            path,
            object,
            graph_name,
        } => add_path(
            constant(subject),
            path,
            constant(object),
            graph_name.is_some(),
            patterns,
        ),
        GraphPattern::Graph { .. } | GraphPattern::Values { .. } | GraphPattern::Service { .. } => {
            ()
        }
        GraphPattern::Join { left, right, .. } | GraphPattern::Minus { left, right, .. } => {
            add_pattern(left, patterns);
            add_pattern(right, patterns);
        }
        #[cfg(feature = "sep-0006")]
        GraphPattern::Lateral { left, right } => {
            add_pattern(left, patterns);
            add_pattern(right, patterns);
        }
        GraphPattern::LeftJoin {
            left,
            right,
            expression,
            ..
        } => {
            add_pattern(left, patterns);
            add_pattern(right, patterns);
            expression.visit_exists(&mut |inner| add_pattern(inner, patterns));
        }
        GraphPattern::Filter { inner, expression }
        | GraphPattern::Extend {
            inner, expression, ..
        } => {
            add_pattern(inner, patterns);
            expression.visit_exists(&mut |inner| add_pattern(inner, patterns));
        }
        GraphPattern::Union { inner } => {
            for inner in inner {
                add_pattern(inner, patterns);
            }
        }
        GraphPattern::OrderBy { inner, .. }
        | GraphPattern::Project { inner, .. }
        | GraphPattern::Distinct { inner }
        | GraphPattern::Reduced { inner }
        | GraphPattern::Slice { inner, .. }
        | GraphPattern::Group { inner, .. } => add_pattern(inner, patterns),
    }
}

fn add_path(
    start: Option<GroundTermPattern>,
    path: &PropertyPathExpression,
    end: Option<GroundTermPattern>,
    named_graph: bool,
    patterns: &mut HashSet<QuadPatternConstants>,
) {
    match path {
        PropertyPathExpression::NamedNode(predicate) => {
            patterns.insert(QuadPatternConstants {
                subject: start,
                predicate: Some(predicate.clone()),
                object: end,
                named_graph,
            });
        }
        PropertyPathExpression::Reverse(path) => add_path(end, path, start, named_graph, patterns),
        PropertyPathExpression::Sequence(a, b) => {
            add_path(start, a, None, named_graph, patterns);
            add_path(None, b, end, named_graph, patterns);
        }
        PropertyPathExpression::Alternative(a, b) => {
            add_path(start.clone(), a, end.clone(), named_graph, patterns);
            add_path(start, b, end, named_graph, patterns);
        }
        PropertyPathExpression::ZeroOrMore(path)
        | PropertyPathExpression::OneOrMore(path)
        | PropertyPathExpression::ZeroOrOne(path) => {
            add_path(start, path, None, named_graph, patterns);
            add_path(None, path, end, named_graph, patterns);
            add_path(None, path, None, named_graph, patterns);
        }
        PropertyPathExpression::NegatedPropertySet(_) => {
            patterns.insert(QuadPatternConstants {
                subject: start,
                predicate: None,
                object: end,
                named_graph,
            });
        }
    }
}
