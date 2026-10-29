package org.neuroanvesha.api;

import java.time.Instant;
import java.util.List;
import java.util.UUID;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

record DashboardStatistics(long totalPatients,long mriScans,long tumorCases,long followUpCases) {}
record RecentAnalysis(UUID runId,UUID studyId,String displayName,Instant scanDate,String status,String predictedClass,Double confidence) {}
record DashboardSummary(DashboardStatistics statistics,List<RecentAnalysis> recentAnalyses) {}
@RestController
class DashboardController {
    private final JdbcTemplate jdbc;
    DashboardController(JdbcTemplate jdbc){this.jdbc=jdbc;}
    @GetMapping("/dashboard/summary") DashboardSummary summary(){
        Long patients=jdbc.queryForObject("SELECT count(*) FROM patients",Long.class);
        Long scans=jdbc.queryForObject("SELECT count(*) FROM mri_scans",Long.class);
        Long tumors=jdbc.queryForObject("SELECT count(DISTINCT j.scan_id) FROM predictions p JOIN analysis_jobs j ON j.id=p.analysis_job_id WHERE lower(p.predicted_class) <> 'no tumor'",Long.class);
        Long followups=jdbc.queryForObject("SELECT count(*) FROM (SELECT patient_id FROM mri_scans WHERE patient_id IS NOT NULL GROUP BY patient_id HAVING count(*) > 1) f",Long.class);
        List<RecentAnalysis> recent=jdbc.query("SELECT j.id,j.scan_id,'MRI scan ' || left(s.id::text,8),COALESCE(s.scan_date::timestamp AT TIME ZONE 'UTC',s.created_at),j.status,p.predicted_class,p.confidence FROM analysis_jobs j JOIN mri_scans s ON s.id=j.scan_id LEFT JOIN predictions p ON p.analysis_job_id=j.id ORDER BY j.created_at DESC LIMIT 8",(rs,n)->new RecentAnalysis(rs.getObject(1,UUID.class),rs.getObject(2,UUID.class),rs.getString(3),rs.getTimestamp(4).toInstant(),rs.getString(5),rs.getString(6),rs.getObject(7)==null?null:rs.getBigDecimal(7).doubleValue()));
        return new DashboardSummary(new DashboardStatistics(patients,scans,tumors,followups),recent);
    }
}
