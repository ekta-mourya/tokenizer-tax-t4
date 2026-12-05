// Run by tests/test_demo.py: prints the simulator's fairness for each policy and workload as JSON.
import { GpuSimulation } from "../demo/sim.js";

const ratios = JSON.parse(process.argv[2]);
const workloads = {
  equal: { eng_Latn: 10, hin_Deva: 10, ben_Beng: 10, tam_Taml: 10, mal_Mlym: 10 },
  skew: { eng_Latn: 30, hin_Deva: 5, ben_Beng: 5, tam_Taml: 5, mal_Mlym: 5 },
};
const result = {};
for (const [name, users] of Object.entries(workloads)) {
  for (const policy of ["fcfs", "token-vtc", "content-vtc"]) {
    const simulation = new GpuSimulation({ tokenRatios: ratios, usersPerLanguage: users, policy });
    simulation.advance(400);
    const { jain, total } = simulation.snapshot();
    result[`${name}/${policy}`] = { jain, total };
  }
}
console.log(JSON.stringify(result));
