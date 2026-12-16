import React, { useEffect, useState } from "react";
import { BrowserRouter, Route, Routes, useNavigate } from "react-router-dom";
import { GuidedTour } from "./components/GuidedTour";
import { Layout } from "./components/Layout";
import { AboutPage } from "./pages/AboutPage";
import { ArchitecturePage } from "./pages/ArchitecturePage";
import { HomePage } from "./pages/HomePage";
import { LiveDemoPage } from "./pages/LiveDemoPage";
import { ResultsPage } from "./pages/ResultsPage";
import { TrainingPage } from "./pages/TrainingPage";
import { WeatherLabPage } from "./pages/WeatherLabPage";

const AppShell: React.FC = () => {
  const navigate = useNavigate();
  const [dark, setDark] = useState<boolean>(() => {
    return localStorage.getItem("lumidrive_theme") === "dark";
  });
  const [tourOpen, setTourOpen] = useState<boolean>(() => {
    return localStorage.getItem("lumidrive_tour_seen") !== "1";
  });
  const [tourStep, setTourStep] = useState(0);
  const [resetKey, setResetKey] = useState(0);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("lumidrive_theme", dark ? "dark" : "light");
  }, [dark]);

  const closeTour = () => {
    setTourOpen(false);
    localStorage.setItem("lumidrive_tour_seen", "1");
  };

  const handleReset = () => {
    setResetKey((k) => k + 1);
    navigate("/demo");
  };

  return (
    <Layout
      dark={dark}
      onToggleDark={() => setDark((d) => !d)}
      onResetApp={handleReset}
      onStartTour={() => {
        setTourStep(0);
        setTourOpen(true);
      }}
    >
      <Routes key={resetKey}>
        <Route path="/" element={<HomePage />} />
        <Route path="/demo" element={<LiveDemoPage />} />
        <Route path="/architecture" element={<ArchitecturePage />} />
        <Route path="/weather-lab" element={<WeatherLabPage />} />
        <Route path="/results" element={<ResultsPage />} />
        <Route path="/training" element={<TrainingPage />} />
        <Route path="/about" element={<AboutPage />} />
      </Routes>

      <GuidedTour
        open={tourOpen}
        step={tourStep}
        onNext={() => setTourStep((s) => s + 1)}
        onPrev={() => setTourStep((s) => Math.max(0, s - 1))}
        onClose={closeTour}
        onGoToDemo={() => navigate("/demo")}
      />
    </Layout>
  );
};

export const App: React.FC = () => (
  <BrowserRouter>
    <AppShell />
  </BrowserRouter>
);

export default App;

