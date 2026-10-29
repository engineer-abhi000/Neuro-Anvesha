import { apiRequest } from './api.js';

function isNonNegativeInteger(value) {
  return Number.isInteger(value) && value >= 0;
}

export async function getDashboardSummary() {
  const data = await apiRequest('/dashboard/summary');
  if (!data || !data.statistics || !Array.isArray(data.recentAnalyses)) {
    throw new Error('Dashboard data could not be read. Please try again later.');
  }

  const statisticKeys = ['totalPatients', 'mriScans', 'tumorCases', 'followUpCases'];
  if (!statisticKeys.every((key) => isNonNegativeInteger(data.statistics[key]))) {
    throw new Error('Dashboard statistics are incomplete. Please contact your administrator.');
  }
  return data;
}
