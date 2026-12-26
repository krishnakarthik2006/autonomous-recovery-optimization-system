
-- ==========================================
-- REFERENCE ONLY — not used by the application.
-- SQLAlchemy manages the live schema via models.py and Alembic migrations.
-- This file documents an early manual schema design for reference.
-- ==========================================
-- AUTONOMOUS RECOVERY AND OPTIMIZATION SYSTEM
-- DATABASE INITIALIZATION
-- ==========================================

CREATE DATABASE IF NOT EXISTS recovery_system;

USE recovery_system;

-- ==========================================
-- 1. NETWORKS
-- Stores different networks being monitored
-- ==========================================

CREATE TABLE IF NOT EXISTS networks (
    network_id INT AUTO_INCREMENT PRIMARY KEY,
    network_name VARCHAR(150) NOT NULL,
    network_type VARCHAR(100),
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ==========================================
-- 2. NODES
-- Stores locations or entities in a network
-- ==========================================

CREATE TABLE IF NOT EXISTS nodes (
    node_id INT AUTO_INCREMENT PRIMARY KEY,
    network_id INT NOT NULL,
    node_name VARCHAR(150) NOT NULL,
    node_type VARCHAR(100),
    latitude DECIMAL(10,7),
    longitude DECIMAL(10,7),
    capacity DECIMAL(12,2),
    status ENUM('ACTIVE','FAILED','UNDER_MAINTENANCE')
        DEFAULT 'ACTIVE',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (network_id)
        REFERENCES networks(network_id)
        ON DELETE CASCADE
);

-- ==========================================
-- 3. EDGES
-- Stores connections between network nodes
-- ==========================================

CREATE TABLE IF NOT EXISTS edges (
    edge_id INT AUTO_INCREMENT PRIMARY KEY,
    network_id INT NOT NULL,
    source_node_id INT NOT NULL,
    destination_node_id INT NOT NULL,
    distance DECIMAL(12,2),
    travel_time DECIMAL(12,2),
    cost DECIMAL(12,2),
    status ENUM('ACTIVE','DISRUPTED')
        DEFAULT 'ACTIVE',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (network_id)
        REFERENCES networks(network_id)
        ON DELETE CASCADE,

    FOREIGN KEY (source_node_id)
        REFERENCES nodes(node_id),

    FOREIGN KEY (destination_node_id)
        REFERENCES nodes(node_id)
);

-- ==========================================
-- 4. DISRUPTIONS
-- Records network failures and disruptions
-- ==========================================

CREATE TABLE IF NOT EXISTS disruptions (
    disruption_id INT AUTO_INCREMENT PRIMARY KEY,
    network_id INT NOT NULL,
    node_id INT NULL,
    edge_id INT NULL,
    disruption_type VARCHAR(100) NOT NULL,
    severity ENUM('LOW','MEDIUM','HIGH','CRITICAL')
        DEFAULT 'MEDIUM',
    description TEXT,
    start_time DATETIME NOT NULL,
    end_time DATETIME NULL,
    status ENUM('ACTIVE','RESOLVED')
        DEFAULT 'ACTIVE',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (network_id)
        REFERENCES networks(network_id),

    FOREIGN KEY (node_id)
        REFERENCES nodes(node_id),

    FOREIGN KEY (edge_id)
        REFERENCES edges(edge_id)
);

-- ==========================================
-- 5. PREDICTIONS
-- Stores ML prediction results
-- ==========================================

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INT AUTO_INCREMENT PRIMARY KEY,
    disruption_id INT NOT NULL,
    predicted_failure_probability DECIMAL(6,5),
    predicted_impact VARCHAR(100),
    model_name VARCHAR(150),
    model_version VARCHAR(50),
    prediction_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (disruption_id)
        REFERENCES disruptions(disruption_id)
);

-- ==========================================
-- 6. RECOVERY STRATEGIES
-- Stores possible recovery approaches
-- ==========================================

CREATE TABLE IF NOT EXISTS recovery_strategies (
    strategy_id INT AUTO_INCREMENT PRIMARY KEY,
    disruption_id INT NOT NULL,
    strategy_name VARCHAR(150) NOT NULL,
    description TEXT,
    estimated_cost DECIMAL(12,2),
    estimated_recovery_time DECIMAL(12,2),
    resource_requirement INT,
    status ENUM('PROPOSED','SELECTED','REJECTED','COMPLETED')
        DEFAULT 'PROPOSED',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (disruption_id)
        REFERENCES disruptions(disruption_id)
);

-- ==========================================
-- 7. OPTIMIZATION RESULTS
-- Stores selected optimization outcomes
-- ==========================================

CREATE TABLE IF NOT EXISTS optimization_results (
    result_id INT AUTO_INCREMENT PRIMARY KEY,
    strategy_id INT NOT NULL,
    objective_value DECIMAL(15,4),
    total_cost DECIMAL(12,2),
    total_recovery_time DECIMAL(12,2),
    algorithm_name VARCHAR(150),
    optimization_status VARCHAR(50),
    execution_time_seconds DECIMAL(10,4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (strategy_id)
        REFERENCES recovery_strategies(strategy_id)
);

-- ==========================================
-- 8. SIMULATION RUNS
-- Stores Monte Carlo simulation results
-- ==========================================

CREATE TABLE IF NOT EXISTS simulation_runs (
    simulation_id INT AUTO_INCREMENT PRIMARY KEY,
    network_id INT NOT NULL,
    simulation_name VARCHAR(150),
    number_of_iterations INT NOT NULL,
    average_recovery_time DECIMAL(12,2),
    average_recovery_cost DECIMAL(12,2),
    success_rate DECIMAL(6,5),
    simulation_parameters JSON,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (network_id)
        REFERENCES networks(network_id)
);

-- ==========================================
-- 9. INDEXES
-- Improve frequently used queries
-- ==========================================

CREATE INDEX idx_nodes_network
ON nodes(network_id);

CREATE INDEX idx_edges_network
ON edges(network_id);

CREATE INDEX idx_disruptions_network
ON disruptions(network_id);

CREATE INDEX idx_disruptions_status
ON disruptions(status);

CREATE INDEX idx_predictions_disruption
ON predictions(disruption_id);

CREATE INDEX idx_strategies_disruption
ON recovery_strategies(disruption_id);

CREATE INDEX idx_simulations_network
ON simulation_runs(network_id);

-- ==========================================
-- 10. VERIFY DATABASE AND TABLES
-- ==========================================

SELECT DATABASE();

SHOW TABLES;
