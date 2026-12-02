import React, { useState } from 'react';
import { motion } from 'framer-motion';
import Navbar from './Navbar';
import HeroBanner from './HeroBanner';
import AnalyzeSection from './AnalyzeSection';
import ShapCard from './ShapCard';
import CalibrationCard from './CalibrationCard';
import CostStrategyCard from './CostStrategyCard';
import ModelZooLeaderboard from './ModelZooLeaderboard';
import BatchInspectionCard from './BatchInspectionCard';
import FileAuditScanner from './FileAuditScanner';
import Footer from './Footer';

// Framer Motion Stagger Animation Variants
const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: {
      staggerChildren: 0.12,
      delayChildren: 0.1,
    },
  },
};

const itemVariants = {
  hidden: { opacity: 0, y: 24 },
  visible: {
    opacity: 1,
    y: 0,
    transition: {
      duration: 0.6,
      ease: [0.16, 1, 0.3, 1],
    },
  },
};

export default function Dashboard() {
  const [activeTab, setActiveTab] = useState('dashboard');

  const scrollToAnalyze = () => {
    setActiveTab('analyze');
    document.getElementById('analyze')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-forest-950 text-sand-200 relative selection:bg-purple-neon/40 selection:text-sand-50">
      {/* Cinematic Ambient Glow Backdrops */}
      <div className="fixed top-0 left-1/4 w-[500px] h-[500px] bg-purple-neon/10 rounded-full blur-[140px] pointer-events-none"></div>
      <div className="fixed bottom-1/4 right-1/4 w-[600px] h-[600px] bg-forest-800/25 rounded-full blur-[160px] pointer-events-none"></div>

      {/* Floating Glassmorphic Navbar */}
      <Navbar activeTab={activeTab} setActiveTab={setActiveTab} />

      {/* Hero Header */}
      <HeroBanner onQuickStart={scrollToAnalyze} />

      {/* Main Bento-Box Dashboard Layout */}
      <main className="max-w-6xl mx-auto px-4 mt-8 space-y-8">
        <motion.div
          variants={containerVariants}
          initial="hidden"
          animate="visible"
          className="space-y-8"
        >
          {/* Bento Item 1: Real-Time Single Transaction Analyzer */}
          {(activeTab === 'dashboard' || activeTab === 'analyze') && (
            <motion.div variants={itemVariants}>
              <AnalyzeSection />
            </motion.div>
          )}

          {/* Bento Item 1.5: File Upload & Batch Fraud Classifier */}
          {(activeTab === 'dashboard' || activeTab === 'files') && (
            <motion.div variants={itemVariants}>
              <FileAuditScanner />
            </motion.div>
          )}

          {/* Bento Item 2 & 3: Recharts ML Graphs (The Stars of the Show) */}
          {(activeTab === 'dashboard' || activeTab === 'shap' || activeTab === 'calibration') && (
            <motion.div variants={itemVariants} className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {(activeTab === 'dashboard' || activeTab === 'shap') && (
                <div className="h-full">
                  <ShapCard />
                </div>
              )}
              {(activeTab === 'dashboard' || activeTab === 'calibration') && (
                <div className="h-full">
                  <CalibrationCard />
                </div>
              )}
            </motion.div>
          )}

          {/* Bento Item 4 & 5: Cost Savings & Model Tournament Leaderboard */}
          {(activeTab === 'dashboard' || activeTab === 'calibration') && (
            <motion.div variants={itemVariants} className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-5 h-full">
                <CostStrategyCard />
              </div>
              <div className="lg:col-span-7 h-full">
                <ModelZooLeaderboard />
              </div>
            </motion.div>
          )}

          {/* Bento Item 6: Batch & Real-Time Stream Inspector */}
          {(activeTab === 'dashboard' || activeTab === 'batch') && (
            <motion.div variants={itemVariants}>
              <BatchInspectionCard />
            </motion.div>
          )}
        </motion.div>
      </main>

      {/* Footer */}
      <Footer />
    </div>
  );
}
