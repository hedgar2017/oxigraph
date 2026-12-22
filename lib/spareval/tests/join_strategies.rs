//! Each strategy of the joins gives the solutions of the evaluation without any optimization.

use oxrdf::{Dataset, GraphName, Literal, NamedNode, NamedOrBlankNode, Quad, Term};
use spareval::{JoinStrategy, QueryEvaluator, QueryResults};
use spargebra::SparqlParser;
use std::error::Error;

const PREFIXES: &str =
    "PREFIX ex: <http://example.com/> PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> ";

fn ex(name: &str) -> NamedNode {
    NamedNode::new_unchecked(format!("http://example.com/{name}"))
}

/// Shops in towns in countries, with names in different cases, classes with a cycle, lists and prices
/// with several datatypes
fn dataset() -> Dataset {
    let mut dataset = Dataset::new();
    let mut add = |s: NamedNode, p: &str, o: Term| {
        let p = p.strip_prefix("rdf:").map_or_else(
            || ex(p),
            |p| NamedNode::new_unchecked(format!("http://www.w3.org/1999/02/22-rdf-syntax-ns#{p}")),
        );
        dataset.insert(&Quad::new(
            NamedOrBlankNode::from(s),
            p,
            o,
            GraphName::DefaultGraph,
        ));
    };
    for (class, parent) in [
        ("Cafe", "Shop"),
        ("Bar", "Shop"),
        ("Shop", "Facility"),
        ("Facility", "Thing"),
        ("Thing", "Facility"),
        ("Church", "Building"),
    ] {
        add(ex(class), "sub", ex(parent).into());
    }
    add(ex("Cafe"), "disjoint", ex("Bar").into());
    add(ex("Church"), "disjoint", ex("Shop").into());
    for i in 0..60 {
        let shop = ex(&format!("shop{i}"));
        let name = format!("Name {}", i % 7);
        let name = if i % 4 < 2 { name } else { name.to_uppercase() };
        add(shop.clone(), "name", Literal::from(name).into());
        add(shop.clone(), "in", ex(&format!("town{}", i % 5)).into());
        add(
            shop.clone(),
            "rdf:type",
            ex(["Cafe", "Bar", "Shop", "Church"][i % 4]).into(),
        );
        if i % 6 == 0 {
            add(shop.clone(), "rdf:type", ex("Church").into());
        }
        let price: Literal = match i % 4 {
            0 => Literal::from(i64::try_from(i / 4).unwrap()),
            1 => Literal::from(f64::from(u32::try_from(i / 4).unwrap())),
            2 => Literal::new_typed_literal(
                format!("{}.0", i / 4),
                NamedNode::new_unchecked("http://www.w3.org/2001/XMLSchema#decimal"),
            ),
            _ => Literal::new_language_tagged_literal_unchecked("none", "en"),
        };
        add(shop.clone(), "price", price.into());
        if i % 3 != 0 {
            add(
                shop.clone(),
                "next",
                ex(&format!("shop{}", (i * 7) % 60)).into(),
            );
        }
        // The list of three shops
        for j in 0..3 {
            let cell = ex(&format!("cell{i}-{j}"));
            if j == 0 {
                add(shop.clone(), "list", cell.clone().into());
            }
            add(
                cell.clone(),
                "rdf:first",
                ex(&format!("shop{}", (i + j * 11) % 60)).into(),
            );
            let rest = if j == 2 {
                NamedNode::new_unchecked("http://www.w3.org/1999/02/22-rdf-syntax-ns#nil")
            } else {
                ex(&format!("cell{i}-{}", j + 1))
            };
            add(cell, "rdf:rest", rest.into());
        }
    }
    for i in 0..5 {
        add(
            ex(&format!("town{i}")),
            "in",
            ex(&format!("country{}", i % 2)).into(),
        );
        add(
            ex(&format!("town{i}")),
            "name",
            Literal::from(format!("name {i}")).into(),
        );
    }
    dataset
}

const QUERIES: &[&str] = &[
    // Closures from many starts and to many ends, also with a cycle
    "SELECT ?s ?c WHERE { ?s a/ex:sub* ?c }",
    "SELECT ?s WHERE { ?s a/ex:sub+ ex:Facility }",
    "SELECT ?s ?t WHERE { ?s ex:next+ ?t . ?t ex:next* ?s }",
    "SELECT ?s ?first ?second WHERE { ?s a/ex:sub* ?first , ?second . ?first ex:disjoint ?second }",
    "SELECT ?a ?b WHERE { ?a (ex:next|^ex:next)* ?b . ?a a ex:Bar ; ex:in ex:town1 }",
    "SELECT ?s ?m WHERE { ?s ex:list/rdf:rest*/rdf:first ?m . ?m a ex:Church }",
    "SELECT ?s ?t WHERE { VALUES ?s { ex:shop1 ex:none } ?s ex:next* ?t }",
    // Equalities of computed values
    "SELECT ?a ?b WHERE { ?a a ex:Cafe ; ex:name ?n . ?b a ex:Shop ; ex:name ?m . FILTER(LCASE(?n) = LCASE(?m)) }",
    "SELECT ?a ?b WHERE { ?a a ex:Cafe ; ex:price ?n . ?b a ex:Shop ; ex:price ?m . FILTER(?n = ?m) }",
    "SELECT ?a ?b WHERE { ?a a ex:Cafe ; ex:price ?n . ?b a ex:Bar ; ex:price ?m . FILTER(?n + 1 = ?m) }",
    "SELECT ?a ?b WHERE { { SELECT ?a (LCASE(?n) AS ?k) WHERE { ?a a ex:Cafe ; ex:name ?n } } ?b ex:in ex:country1 ; ex:name ?m . FILTER(LCASE(?m) = ?k) }",
    "SELECT ?a ?b WHERE { ?a a ex:Cafe . OPTIONAL { ?a ex:next/ex:name ?n } ?b a ex:Bar ; ex:name ?m . FILTER(?n = ?m) }",
    "SELECT ?a ?b WHERE { ?a a ex:Cafe ; ex:name ?n . ?b a ex:Bar ; ex:name ?m . FILTER(sameTerm(?n, ?m)) }",
    // Halves with one and with two variables in common
    "SELECT ?a ?b WHERE { ?a ex:in ?t ; a ?x ; ex:name ?n . ?x ex:sub* ex:Shop . ?b ex:in ?t ; a ?y ; ex:name ?m . ?y ex:sub* ex:Shop . FILTER(STR(?a) < STR(?b) && STRSTARTS(LCASE(?m), LCASE(?n))) }",
    "SELECT ?a ?b WHERE { ?a ex:in ?t ; a ?x ; ex:name ?n . ?x ex:sub* ex:Shop . ?b ex:in ?t ; a ?y ; ex:name ?n . ?y ex:sub* ex:Shop . FILTER(?a != ?b) }",
    // Constants of a variable
    "SELECT ?s ?p ?o WHERE { ?s ?p ?o . FILTER(?p IN (ex:in, ex:next, ex:in)) ?s a ex:Church }",
    "SELECT ?s ?t WHERE { ?s a ?t . FILTER(?t = ex:Cafe || ?t = ex:none) }",
    "SELECT ?s ?o WHERE { ?s ex:price ?o . FILTER(?o IN (1, 2.0, 3)) }",
    // Parts that are evaluated for each solution
    "SELECT ?s ?x WHERE { ?s ex:in ex:town1 . { ?s ex:next ?x } UNION { ?x ex:next ?s . ?x a ex:Cafe } UNION { ?s a ?c . ?x ex:disjoint ?c } }",
    "SELECT ?s ?x ?y WHERE { ?s a ex:Bar . OPTIONAL { ?s ex:next ?x . OPTIONAL { ?x ex:in ?t . ?t ex:in ?y } } }",
    "SELECT ?s WHERE { ?s ex:name ?n . FILTER NOT EXISTS { ?s ex:next ?x . { ?x a ex:Church } UNION { ?x a ?c . ?c ex:sub* ex:Shop } } }",
    "SELECT ?s ?x WHERE { ?s a ex:Cafe . OPTIONAL { ?s ex:next ?x } FILTER(!BOUND(?x) || NOT EXISTS { ?x a ?c . ?c ex:disjoint ?d }) }",
    "SELECT ?s WHERE { ?s a ex:Cafe MINUS { ?s ex:next ?x . ?x a/ex:sub* ex:Shop } }",
    "SELECT ?t (COUNT(DISTINCT ?s) AS ?n) WHERE { ?s ex:in ?t ; a/ex:sub* ex:Facility } GROUP BY ?t",
    "SELECT ?a ?b WHERE { ?a a ex:Church . ?b ex:in ex:country0 }",
    "SELECT ?s ?p ?o ?q WHERE { ?s ?p ?o . ?o ?q ex:country0 }",
    "SELECT ?s WHERE { ?s ?p ?o . ?s ex:in ex:town2 . FILTER(STR(?o) = \"Name 2\") }",
];

fn solutions(
    evaluator: &QueryEvaluator,
    query: &str,
    dataset: &Dataset,
) -> Result<Vec<String>, Box<dyn Error>> {
    let query = SparqlParser::new().parse_query(&format!("{PREFIXES}{query}"))?;
    let QueryResults::Solutions(solutions) = evaluator.prepare(&query).execute(dataset)? else {
        return Err("not a SELECT query".into());
    };
    let mut solutions = solutions
        .map(|solution| {
            let mut values = solution?
                .iter()
                .map(|(variable, value)| format!("{variable} {value}"))
                .collect::<Vec<_>>();
            values.sort();
            Ok(values.join(" "))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    solutions.sort();
    Ok(solutions)
}

#[test]
fn each_strategy_gives_the_solutions_without_optimizations() -> Result<(), Box<dyn Error>> {
    let dataset = dataset();
    for query in QUERIES {
        let expected = solutions(
            &QueryEvaluator::new().without_optimizations(),
            query,
            &dataset,
        )?;
        assert!(!expected.is_empty(), "No solution: {query}");
        for strategy in [
            JoinStrategy::Cheapest,
            JoinStrategy::Careful,
            JoinStrategy::Lookups,
        ] {
            for evaluator in [
                QueryEvaluator::new().with_dataset_statistics(),
                QueryEvaluator::new(),
            ] {
                assert_eq!(
                    solutions(&evaluator.with_join_strategy(strategy), query, &dataset)?,
                    expected,
                    "{strategy:?}: {query}"
                );
            }
        }
    }
    Ok(())
}
